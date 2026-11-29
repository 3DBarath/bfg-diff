#!/usr/bin/env bash
set -euo pipefail

# Recovery & external eval script for Qwen/Qwen2.5-1.5B (v4.2 + v5.2b K=2 w5)

HF_REPO="${HF_REPO:-3DBarath/bfg-diff-ckpts}"
MODEL="Qwen/Qwen2.5-1.5B"
DATA_PATH="data/onpolicy_1.5b_15k_clean.pt"
VOCAB_PATH="data/draft_vocab_32k.pt"
V42_DIR="runs/v42_1.5b_tail"
V52B_DIR="runs/v52b_1.5b_k2_w5"
LOG_DIR="runs/logs"

if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "[ERROR] HF_TOKEN is not set. Export HF_TOKEN before running." >&2
    exit 1
fi
mkdir -p data "${LOG_DIR}" "${V42_DIR}" "${V52B_DIR}"

# Sync dataset & vocab from HF if missing
for f in "${DATA_PATH}" "${VOCAB_PATH}"; do
    if [[ ! -f "${f}" ]]; then
        python tools/hf_sync.py --action download --repo "${HF_REPO}" --local_path "${f}" || true
    fi
done

# Sync or regenerate v4.2 checkpoint
if [[ ! -f "${V42_DIR}/final.pt" ]]; then
    python tools/hf_sync.py --action download --repo "${HF_REPO}" --local_path "${V42_DIR}/final.pt" || true
fi
if [[ ! -f "${V42_DIR}/final.pt" ]]; then
    echo "[recover] Regenerating 1.5B v4.2 checkpoint..."
    CUDA_VISIBLE_DEVICES=0 python train.py \
        --model "${MODEL}" \
        --data "${DATA_PATH}" \
        --draft_vocab "${VOCAB_PATH}" \
        --batch_size 4 \
        --grad_accum 2 \
        --steps 5000 \
        --slice_mode tail \
        --hf_repo "${HF_REPO}" \
        --out "${V42_DIR}" \
        2>&1 | tee "${LOG_DIR}/recover_1.5b_v42.log"
fi

# Sync or regenerate v5.2b K=2 w5 checkpoint
if [[ ! -f "${V52B_DIR}/final.pt" ]]; then
    python tools/hf_sync.py --action download --repo "${HF_REPO}" --local_path "${V52B_DIR}/final.pt" || true
fi
if [[ ! -f "${V52B_DIR}/final.pt" ]]; then
    echo "[recover] Regenerating 1.5B v5.2b K=2 w5 checkpoint..."
    CUDA_VISIBLE_DEVICES=0 python train.py \
        --model "${MODEL}" \
        --data "${DATA_PATH}" \
        --draft_vocab "${VOCAB_PATH}" \
        --init_ckpt "${V42_DIR}/final.pt" \
        --freeze_pass1 \
        --k_steps 2 \
        --window_size 5 \
        --batch_size 4 \
        --grad_accum 2 \
        --steps 3000 \
        --slice_mode tail \
        --hf_repo "${HF_REPO}" \
        --out "${V52B_DIR}" \
        2>&1 | tee "${LOG_DIR}/recover_1.5b_v52b.log"
fi

# Ensure both checkpoints are uploaded to HF
python tools/hf_sync.py --action upload --repo "${HF_REPO}" --local_path "${V42_DIR}/final.pt" || true
python tools/hf_sync.py --action upload --repo "${HF_REPO}" --local_path "${V52B_DIR}/final.pt" || true

# Run external evaluation on 1.5B
echo "[eval] Running tools/eval_external.py on 1.5B..."
CUDA_VISIBLE_DEVICES=0 python tools/eval_external.py \
    --model "${MODEL}" \
    --ckpt "${V52B_DIR}/final.pt" \
    --draft_vocab "${VOCAB_PATH}" \
    --suites humaneval,gsm8k,mtbench \
    --num_prompts 30 \
    --out_json "${LOG_DIR}/eval_1.5b_v52b_k2_w5.json"

python tools/hf_sync.py --action upload --repo "${HF_REPO}" --local_path "${LOG_DIR}/eval_1.5b_v52b_k2_w5.json" || true
echo "[done] 1.5B recovery & eval complete."
