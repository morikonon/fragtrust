#!/usr/bin/env bash
# Published pretrained ByteResNet (Byte2Image + ResNet-18, 4096 B, scenario 1) as an extra run, no training
# (docs/byteresnet.md): download the authors' checkpoint archive, pick the checkpoint that fits the model,
# write results/runs/byteresnet_pre/, analyse, rebuild the paper assets. Safe to rerun: the download
# resumes and a finished run is skipped. Stops if the test accuracy is below 81.5 % (published 82.1 %).
# Usage: scripts/run_byteresnet.sh [path of the checkpoint inside the archive]
source "$(dirname "$0")/_common.sh"
member="${1:-}"
dir=data/external/byteresnet
archive="$dir/checkpoints.tar.gz"
listing="$dir/listing.txt"
extracted="$dir/extracted"
data=data/processed/fft75_4096_s1_v1
drive_id=1e_Ou7UDajOGCLaCy-KYgmSOYcjFQnj3g
archive_bytes=1887017520
mkdir -p results/logs "$extracted"
exec > >(tee -a results/logs/byteresnet.log) 2>&1

step "preflight"
python -c "import timm" 2>/dev/null || { echo "timm is missing: rerun scripts/setup_server.sh (installs the external extra)" >&2; exit 1; }
[[ -f "$data/manifest.json" ]] || { echo "$data is not prepared: run scripts/run_base_plan.sh (data step) first" >&2; exit 1; }

size() { if [[ -f "$1" ]]; then wc -c < "$1" | tr -d ' '; else echo 0; fi; }
if [[ "$(size "$archive")" == "$archive_bytes" ]]; then
    step "archive present ($archive, $archive_bytes bytes)"
else
    step "downloading the checkpoint archive from Google Drive (1.8 GB, resumes) -> $archive"
    curl -L --fail --retry 5 -C - -o "$archive" \
        "https://drive.usercontent.google.com/download?id=$drive_id&export=download&confirm=t"
    if [[ "$(size "$archive")" != "$archive_bytes" ]]; then
        echo "archive has $(size "$archive") bytes, expected $archive_bytes: delete it and rerun, or use gdown (docs/byteresnet.md)" >&2
        exit 1
    fi
fi

if [[ ! -s "$listing" ]]; then
    step "listing the archive (one pass over 1.8 GB) -> $listing"
    tar tzf "$archive" > "$listing"
fi
step "directories with 4k in their path ($(wc -l < "$listing") entries in the archive)"
grep -i 4k "$listing" | sed 's|/[^/]*$||' | sort -u || echo "(no path contains '4k')"

if [[ -z "$member" ]]; then
    candidates=()
    while IFS= read -r line; do candidates+=("$line"); done < <(grep -E '(^|/)model_50$' "$listing")
    if ((${#candidates[@]} == 0)); then
        echo "no model_50 in the archive: ByteResNet is not available, drop the row (docs/byteresnet.md)" >&2
        exit 1
    fi
    step "extracting ${#candidates[@]} model_50 files -> $extracted"
    tar xzf "$archive" -C "$extracted" "${candidates[@]}"

    step "which of them is ByteResNet for 4096-byte blocks and 75 classes (keys and shapes)"
    fits=$(python - "$extracted" "${candidates[@]}" <<'EOF'
import sys
from pathlib import Path

from fragtrust.models.byteresnet import ByteResNet, published_state_dict

root, members = Path(sys.argv[1]), sys.argv[2:]
model = ByteResNet(75, 4096)
for member in members:
    try:
        published_state_dict(root / member, model)
    except Exception as error:
        print(f"  no:  {member} ({type(error).__name__}: {str(error)[:120]})", file=sys.stderr)
        continue
    print(f"  yes: {member}", file=sys.stderr)
    print(member)
EOF
)
    n_fits=$(grep -c . <<< "$fits" || true)
    if ((n_fits != 1)); then
        echo "$n_fits checkpoints fit; pick the 4k scenario-1 ResNet one from the list above and rerun:" >&2
        echo "  bash scripts/run_byteresnet.sh <path inside the archive>" >&2
        exit 1
    fi
    member="$fits"
else
    step "extracting $member -> $extracted"
    tar xzf "$archive" -C "$extracted" "$member"
fi
echo "checkpoint: $member"

step "logits for val_a, val_b, test and the probes (GPU) -> results/runs/byteresnet_pre/"
ft external-run --name byteresnet --checkpoint "$extracted/$member" --data "$data"

step "trust analysis, summary, paper figures and tables"
ft analyze results/runs/byteresnet_pre
ft summarize
ft report
echo
echo "ByteResNet finished: results/runs/byteresnet_pre/ (log: results/logs/byteresnet.log)"
