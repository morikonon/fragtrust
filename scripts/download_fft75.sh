#!/usr/bin/env bash
# Downloads FFT-75 scenario 1, 4096-byte blocks: train.npz, val.npz, test.npz (DataPort serves them
# as separate files). Each argument is a signed S3 URL valid for one hour; see README "Get the data".
# If a transfer stops, rerun with fresh links: wget -c resumes.
# Usage: scripts/download_fft75.sh "<train URL>" "<val URL>" "<test URL>"
source "$(dirname "$0")/_common.sh"

if (($# != 3)); then
    echo 'usage: scripts/download_fft75.sh "<train URL>" "<val URL>" "<test URL>"' >&2
    exit 1
fi
mkdir -p data/raw/4k_1
for pair in "train:$1" "val:$2" "test:$3"; do
    name="${pair%%:*}"
    url="${pair#*:}"
    step "$name.npz"
    wget -c --tries=20 --retry-connrefused --progress=dot:giga -O "data/raw/4k_1/$name.npz" "$url"
done
step "checksums"
sha256sum data/raw/4k_1/*.npz | tee data/raw/4k_1/SHA256SUMS
ls -la data/raw/4k_1
