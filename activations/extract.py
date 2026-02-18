#!/usr/bin/env python3
"""Batch extraction of Magenta RT temporal decoder activations."""

import argparse
import concurrent.futures
import math
import pickle
import re
from pathlib import Path
from typing import Iterable, Optional

import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict
from tqdm import tqdm

import magenta_rt.audio
import magenta_rt.system
import magenta_rt.utils


SYSTEM = None
SYSTEM_TAG = None


def _construct_system_in_worker_thread(**kwargs):
  # Match notebook behavior: avoid event-loop interactions in some environments.
  with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
    return executor.submit(magenta_rt.system.MagentaRT, **kwargs).result()


def init_system(tag: str = "large"):
  """Initializes a global MagentaRT instance exactly once for a tag."""
  global SYSTEM, SYSTEM_TAG
  if SYSTEM is None or SYSTEM_TAG != tag:
    SYSTEM = _construct_system_in_worker_thread(tag=tag, lazy=False)
    SYSTEM_TAG = tag
  return SYSTEM


def _pad_waveform(
    waveform: magenta_rt.audio.Waveform, target_num_samples: int
) -> magenta_rt.audio.Waveform:
  if waveform.num_samples >= target_num_samples:
    return waveform
  pad = np.zeros(
      (target_num_samples - waveform.num_samples, waveform.num_channels),
      dtype=np.float32,
  )
  return magenta_rt.audio.Waveform(
      np.concatenate([waveform.samples, pad], axis=0),
      waveform.sample_rate,
  )


def _extract_decoder_intermediates(intermediates, layers=None):
  flat = flatten_dict(intermediates)
  layer_acts = []
  for key, value in flat.items():
    parts = tuple(map(str, key)) if isinstance(key, tuple) else (str(key),)
    path = "/".join(parts)
    match = re.search(r"(?:^|/)temporal_layers_(\d+)(?:/|$)", path)
    if match is None:
      continue
    layer_idx = int(match.group(1))
    if layers is not None and layer_idx not in layers:
      continue

    arr = value[-1] if isinstance(value, (tuple, list)) else value
    arr = np.asarray(arr)
    layer_acts.append(
        {
            "layer": layer_idx,
            "path": path,
            "value": arr,
        }
    )
  layer_acts.sort(key=lambda d: (d["layer"], d["path"]))
  return layer_acts


def _build_encoder_input_tokens(rt, context_tokens, style):
  codec_tokens_lm = magenta_rt.utils.rvq_to_llm(
      context_tokens,
      rt.config.codec_rvq_codebook_size,
      rt.config.vocab_codec_offset,
  )
  style_tokens = rt.style_model.tokenize(style)
  style_tokens = style_tokens[: rt.config.encoder_style_rvq_depth]
  style_tokens_lm = magenta_rt.utils.rvq_to_llm(
      style_tokens,
      rt.config.style_rvq_codebook_size,
      rt.config.vocab_style_offset,
  )
  return np.concatenate(
      [
          codec_tokens_lm[:, : rt.config.encoder_codec_rvq_depth].reshape(-1),
          style_tokens_lm,
      ],
      axis=0,
  )


def _run_decoder_with_capture(
    rt,
    interactive_model,
    params,
    encoder_input_tokens,
    decoder_tokens,
    layers=None,
):
  decoder_input_tokens = magenta_rt.utils.rvq_to_llm(
      decoder_tokens,
      rt.config.codec_rvq_codebook_size,
      rt.config.vocab_codec_offset,
  ).reshape(-1)

  _, mutable_vars = interactive_model.model.module.apply(
      {"params": params},
      encoder_input_tokens=jnp.asarray(
          encoder_input_tokens[np.newaxis, :], dtype=jnp.int32
      ),
      decoder_input_tokens=jnp.asarray(
          decoder_input_tokens[np.newaxis, :], dtype=jnp.int32
      ),
      decoder_target_tokens=jnp.asarray(
          decoder_input_tokens[np.newaxis, :], dtype=jnp.int32
      ),
      enable_dropout=False,
      decode=False,
      capture_intermediates=True,
      mutable=["intermediates"],
  )

  intermediates = mutable_vars.get("intermediates", {})
  return _extract_decoder_intermediates(intermediates, layers=layers)


def iter_2s_chunk_dicts_from_10s_chunk(
    audio_chunk,
    rt,
    interactive_model,
    params,
    layers=None,
):
  """Yields per-2s activation dicts for a single <=10s audio chunk."""
  ten_s_samples = round(rt.style_model.config.clip_length * rt.sample_rate)
  two_s_samples = round(rt.config.chunk_length * rt.sample_rate)
  two_s_frames = rt.config.chunk_length_frames

  original_length = audio_chunk.seconds
  padded_10s = _pad_waveform(audio_chunk, ten_s_samples)

  style = np.asarray(rt.style_model.embed(padded_10s))
  tokens_full = np.asarray(rt.codec.encode(padded_10s))
  context_tokens = tokens_full[:, : rt.config.decoder_codec_rvq_depth]

  encoder_input_tokens = _build_encoder_input_tokens(rt, context_tokens, style)

  num_valid_2s = max(1, int(math.ceil(original_length / rt.config.chunk_length)))
  num_valid_2s = min(num_valid_2s, rt.config.context_num_chunks)

  for i in range(num_valid_2s):
    frame_start = i * two_s_frames
    frame_end = frame_start + two_s_frames
    decoder_tokens = context_tokens[frame_start:frame_end]

    activations = _run_decoder_with_capture(
      rt,
      interactive_model,
      params,
      encoder_input_tokens,
      decoder_tokens,
      layers=layers,
    )

    start_samples = i * two_s_samples
    remaining_samples = max(0, audio_chunk.num_samples - start_samples)
    chunk_length = min(
        rt.config.chunk_length, remaining_samples / float(rt.sample_rate)
    )

    yield {
        "chunk_length": chunk_length,
        "style": style,
        "tokens": np.asarray(decoder_tokens),
        "activations": activations,
    }


def get_activations(filepath, layers=None, rt=None, tag: str = "large"):
  """Extracts per-2s activations using 10s style/codec windows."""
  if layers is not None:
    layers = {int(x) for x in layers}

  if rt is None:
    rt = init_system(tag=tag)

  waveform = magenta_rt.audio.Waveform.from_file(filepath).as_stereo().resample(
      rt.sample_rate
  )

  ten_s_samples = round(rt.style_model.config.clip_length * rt.sample_rate)
  interactive_model = rt._interactive_model
  params = interactive_model.train_state.params

  all_chunks = []
  for start in range(0, waveform.num_samples, ten_s_samples):
    chunk_10s = waveform[start : start + ten_s_samples]
    all_chunks.extend(
        iter_2s_chunk_dicts_from_10s_chunk(
            chunk_10s,
            rt=rt,
            interactive_model=interactive_model,
            params=params,
            layers=layers,
        )
    )
  return all_chunks


def find_audio_files(root: Path) -> list[Path]:
  exts = {".wav", ".mp3"}
  return sorted(
      p
      for p in root.rglob("*")
      if p.is_file() and p.suffix.lower() in exts
  )


def output_path_for(input_root: Path, output_root: Path, audio_path: Path) -> Path:
  rel = audio_path.relative_to(input_root)
  # Preserve source extension to avoid stem collisions (.wav vs .mp3).
  return output_root / rel.parent / f"{rel.name}.pkl"


def parse_layers(layers_arg: Optional[str]) -> Optional[set[int]]:
  if not layers_arg:
    return None
  parsed = set()
  for token in layers_arg.split(","):
    token = token.strip()
    if not token:
      continue
    parsed.add(int(token))
  return parsed


def run(
    input_dir: Path,
    output_dir: Path,
    layers: Optional[set[int]],
    tag: str,
) -> int:
  if not input_dir.exists() or not input_dir.is_dir():
    raise ValueError(f"Input directory not found: {input_dir}")

  # Instantiate a single global model before processing.
  rt = init_system(tag=tag)

  audio_files = find_audio_files(input_dir)
  if not audio_files:
    print(f"No .wav/.mp3 files found under {input_dir}")
    return 0

  output_dir.mkdir(parents=True, exist_ok=True)
  failures = []

  for audio_path in tqdm(audio_files, desc="Extracting activations"):
    try:
      chunks = get_activations(str(audio_path), layers=layers, rt=rt)
      out_path = output_path_for(input_dir, output_dir, audio_path)
      out_path.parent.mkdir(parents=True, exist_ok=True)
      payload = {
          "input_path": str(audio_path),
          "relative_path": str(audio_path.relative_to(input_dir)),
          "num_chunks": len(chunks),
          "chunks": chunks,
      }
      with out_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:  # pylint: disable=broad-except
      failures.append((audio_path, str(exc)))

  if failures:
    print(f"\nCompleted with {len(failures)} failures:")
    for path, err in failures[:20]:
      print(f"  - {path}: {err}")
    if len(failures) > 20:
      print(f"  ... and {len(failures) - 20} more")
    return 1

  print(f"Done. Wrote {len(audio_files)} pickle files under {output_dir}")
  return 0


def build_arg_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      description=(
          "Extract Magenta RT temporal decoder activations from audio files."
      )
  )
  parser.add_argument("input_dir", type=Path, help="Input directory to scan")
  parser.add_argument("output_dir", type=Path, help="Output directory for .pkl")
  parser.add_argument(
      "--layers",
      type=str,
      default=None,
      help="Optional comma-separated decoder layer indices (e.g., 0,1,2)",
  )
  parser.add_argument(
      "--tag",
      type=str,
      choices=["base", "large"],
      default="large",
      help="Magenta RT model tag to load (base or large).",
  )
  return parser


def main():
  parser = build_arg_parser()
  args = parser.parse_args()
  layers = parse_layers(args.layers)
  exit_code = run(
      args.input_dir.resolve(),
      args.output_dir.resolve(),
      layers,
      args.tag,
  )
  raise SystemExit(exit_code)


if __name__ == "__main__":
  main()
