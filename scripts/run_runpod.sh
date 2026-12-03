#!/usr/bin/env bash
# Rented-GPU plan for the paper's open items, in priority order; every step skips finished work, so after
# a crash or a stopped pod simply rerun. Needs data/raw/4k_1 (scripts/download_fft75.sh) and the earlier
# results/runs copied from the Mac. LightGBM seeds 1 and 2 run on the CPUs alongside the GPU jobs.
# Usage: scripts/run_runpod.sh
source "$(dirname "$0")/_common.sh"
mkdir -p results/logs
exec > >(tee -a results/logs/runpod.log) 2>&1

step "data"
ft prepare --config configs/data/fft75_4096_s1_v1.yaml

step "pretrained ByteResNet (inference only)"
bash scripts/run_byteresnet.sh || echo "ByteResNet failed: see results/logs/byteresnet.log; continuing" >&2

step "LightGBM seeds 1 and 2 on the CPUs in the background (results/logs/lgbm.out)"
ft train --config configs/models/lgbm.yaml --seed 1 2 > results/logs/lgbm.out 2>&1 &
lgbm_pid=$!
trap 'kill "$lgbm_pid" 2>/dev/null || true' EXIT

step "extra seeds on the GPU"
ft train --config configs/models/cnn_m.yaml --seed 2
ft train --config configs/models/transformer.yaml --seed 1 2

step "waiting for LightGBM"
wait "$lgbm_pid" || echo "LightGBM seeds 1-2 failed: see results/logs/lgbm.out; continuing" >&2

step "ensemble, analysis, report"
ft ensemble --name cnn_m_ens results/runs/cnn_m_s0 results/runs/cnn_m_s1 results/runs/cnn_m_s2
ft analyze
ft summarize
ft report
ft status
echo "runpod plan finished"
