#!/usr/bin/env bash
# Run export on an Internet-connected staging machine, or load on an offline Docker host.
set -euo pipefail
action=${1:?use export or load}
arch=${2:-$(uname -m)}
case "$arch" in
  arm64|aarch64) arch=arm64; digest=6daa638ff48c1aaaad61a74a0fdfb7721ab4833d44e2b8971fc486099bdb46cb ;;
  x86_64|amd64) arch=amd64; digest=2beaf9f0f29fd15ddb46fdb9e9ddfbada39834abe6b4692e07c52fa04c7f14f5 ;;
  *) echo "Unsupported Linux CPU: $arch" >&2; exit 2 ;;
esac
archive="${IMAGE_DIR:-.}/910b-$arch.oci.tar"
case "$action" in
  export)
    skopeo copy --retry-times 3 --override-os linux --override-arch "$arch" \
      "docker://quay.io/ascend/triton@sha256:$digest" "oci-archive:$archive.partial:resround-910b"
    mv "$archive.partial" "$archive" ;;
  load)
    if command -v skopeo >/dev/null; then
      skopeo copy "oci-archive:$archive" docker-daemon:resround-910b:offline
    else
      python3 "$(dirname "$0")/load_image.py" "$archive"
    fi ;;
  *) echo "Use export or load" >&2; exit 2 ;;
esac
