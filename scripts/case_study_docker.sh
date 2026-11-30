#!/usr/bin/env bash
# Case study on a Mac without the server: only the FAT32 tools (dosfstools + mtools) run in a local
# Docker container; the build logic, the scan (CPU by default), the evaluation and the report run in
# the Mac Python environment through scripts/run_case_study.sh. Needs Docker Desktop and the tools
# image, built once (docs/case_study_mac.md).
# Usage: scripts/case_study_docker.sh [configs/case_study/fat32_1g.yaml]
source "$(dirname "$0")/_common.sh"
IMAGE=fragtrust-fat-tools
TOOLS=(mkfs.fat mcopy mdel mmd)

step "preflight: Docker and the $IMAGE image"
if ! docker version --format "{{.Server.Version}}" >/dev/null 2>&1; then
    echo "Docker is not running: start Docker.app and retry" >&2
    exit 1
fi
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "image $IMAGE not found. Build it once (pulls alpine:3.20, about 4 MB, and the dosfstools and mtools packages):" >&2
    echo "  docker build -t $IMAGE -f docker/fat-tools.Dockerfile docker" >&2
    exit 1
fi

# The builder hands the tools paths in the repository and in its temp directory, so both are
# mounted at the same paths; the resolved TMPDIR avoids the /var -> /private/var symlink.
tmp=$(cd "${TMPDIR:-/tmp}" && pwd -P)
name="fragtrust-fat-tools-$$"
shims=$(mktemp -d)
cleanup() {
    docker rm -f "$name" >/dev/null 2>&1 || true
    rm -rf "$shims"
}
trap cleanup EXIT
docker run -d --rm --name "$name" -v "$PWD:$PWD" -v "$tmp:$tmp" "$IMAGE" sleep infinity >/dev/null
for tool in "${TOOLS[@]}"; do
    printf '#!/usr/bin/env bash\nexec docker exec -w "$PWD" -e MTOOLS_SKIP_CHECK=1 %s %s "$@"\n' "$name" "$tool" > "$shims/$tool"
    chmod +x "$shims/$tool"
done
echo "container $name: ${TOOLS[*]} from $IMAGE ($(docker exec "$name" mkfs.fat --help 2>&1 | head -n 1));" \
     "mounted: $PWD and $tmp"

PATH="$shims:$PATH" TMPDIR="$tmp" CASE_SCAN_DEVICE="${CASE_SCAN_DEVICE:-cpu}" bash scripts/run_case_study.sh "$@"
