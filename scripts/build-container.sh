#!/bin/sh
# Linux native build, shared by Docker and Podman. Never send the checkout,
# credentials or checkpoint cache to the image builder.
set -eu
cd "$(dirname "$0")/.."
runtime=${CONTAINER_ENGINE:-docker}
backend=${1:-rocm}
image=${2:-crowdgpt-v2:local-$backend}
case "$backend" in
    rocm|cuda|vulkan) ;;
    *) echo "Choose rocm, cuda or vulkan" >&2; exit 2 ;;
esac
context=$(mktemp -d)
trap 'rm -f "$context/crowdgpt-client" "$context/Dockerfile"; rmdir "$context"' EXIT
cargo build --locked --release -p cg-client --no-default-features --features "$backend"
cp "${CARGO_TARGET_DIR:-target}/release/crowdgpt-client" "$context/"
cp Dockerfile "$context/"
"$runtime" build -t "$image" "$context"
"$runtime" run --rm --network none "$image" --version
