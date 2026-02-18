ARG BASE_IMAGE=us-docker.pkg.dev/brain-magenta/magenta-rt/magenta-rt:gpu
FROM ${BASE_IMAGE}

WORKDIR /magenta-realtime

COPY activations/extract.py /magenta-realtime/activations/extract.py
COPY magenta_rt /magenta-realtime/magenta_rt

# Defaults can be overridden at runtime with -e INPUT_DIR=... -e OUTPUT_DIR=...
ENV INPUT_DIR=/input
ENV OUTPUT_DIR=/output

CMD ["bash", "-lc", "python /magenta-realtime/activations/extract.py \"${INPUT_DIR}\" \"${OUTPUT_DIR}\""]
