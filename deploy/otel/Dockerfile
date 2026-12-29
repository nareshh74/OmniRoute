# Layer A: upstream OmniRoute image + OTel preload.
# Build: docker build -t omniroute-otel:local deploy/otel
# To layer on an image built from this source tree (the root Dockerfile's runner-cli target):
#   docker build --build-arg BASE_IMAGE=<image> -t omniroute-otel:local deploy/otel
ARG BASE_IMAGE=cheaperinference/omniroute:latest
FROM ${BASE_IMAGE}
USER root
WORKDIR /otel
COPY package.json preload.cjs ./
RUN npm install --omit=dev --no-audit --no-fund && chown -R node:node /otel
USER node
WORKDIR /app
ENV NODE_OPTIONS="--max-old-space-size=1024 --require=/otel/preload.cjs"
