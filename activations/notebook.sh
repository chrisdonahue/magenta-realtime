#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $0 --gpu <gpu_id> [--port <local_port>] [--token <jupyter_token>]"
  echo "Example: $0 --gpu 5 --port 8888"
}

GPU_ID=""
PORT="8888"
JUPYTER_TOKEN=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu)
      if [[ $# -lt 2 ]]; then
        usage
        exit 1
      fi
      GPU_ID="$2"
      shift 2
      ;;
    --port)
      if [[ $# -lt 2 ]]; then
        usage
        exit 1
      fi
      PORT="$2"
      shift 2
      ;;
    --token)
      if [[ $# -lt 2 ]]; then
        usage
        exit 1
      fi
      JUPYTER_TOKEN="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ -z "${GPU_ID}" ]]; then
  echo "Missing required argument: --gpu"
  usage
  exit 1
fi

if ! [[ "${PORT}" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "Invalid --port value: ${PORT}"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST_MAGENTA_RT_DIR="$(cd "${SCRIPT_DIR}/../magenta_rt" && pwd)"
HOST_CACHE_DIR="${HOME}/.cache/magenta_rt"
IMAGE_NAME="${IMAGE_NAME:-magenta-rt-vscode}"

if [[ ! -d "${HOST_MAGENTA_RT_DIR}" ]]; then
  echo "Expected directory not found: ${HOST_MAGENTA_RT_DIR}"
  exit 1
fi

mkdir -p "${HOST_CACHE_DIR}"

docker build -t "${IMAGE_NAME}" -f "${SCRIPT_DIR}/Dockerfile-notebook" "${SCRIPT_DIR}"

if [[ -z "${JUPYTER_TOKEN}" ]]; then
  JUPYTER_TOKEN="$(python3 - <<'PY'
import secrets
print(secrets.token_urlsafe(24))
PY
)"
fi

echo "Starting Jupyter server in container..."
echo "Connect from local VSCode with:"
echo "  http://127.0.0.1:${PORT}/?token=${JUPYTER_TOKEN}"

docker run --rm -it \
  --gpus "device=${GPU_ID}" \
  -p "127.0.0.1:${PORT}:8888" \
  -e "JUPYTER_TOKEN=${JUPYTER_TOKEN}" \
  -v "${HOST_CACHE_DIR}:/magenta-realtime/cache" \
  -v "${HOST_MAGENTA_RT_DIR}:/magenta-realtime/magenta_rt" \
  "${IMAGE_NAME}"
