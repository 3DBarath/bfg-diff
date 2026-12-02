#!/usr/bin/env bash
set -euo pipefail

# Resumable 2x T4 Kaggle pipeline for Qwen/Qwen2.5-3B (0.593% PEFT)

HF_REPO="${HF_REPO:-3DBarath/bfg-diff-ckpts}"
MODEL="Qwen/Qwen2.5-3B"
DATA_PATH="data/onpolicy_3b_15k.pt"
VOCAB_PATH="data/draft_vocab_32k_3b.pt"
STAGE1_DIR="runs/v42_3b_tail"
STAGE2_K2_DIR="runs/v52b_3b_k2_w5"
STAGE2_K3_DIR="runs/v52b_3b_k3_w5"
LOG_DIR="runs/logs"

if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "[init] HF_TOKEN not set; running in local-only mode (skipping HF Hub sync)."
    USE_HF=0
else
    echo "[init] HF_REPO=${HF_REPO} MODEL=${MODEL}"
    USE_HF=1
fi
mkdir -p data "${LOG_DIR}" "${STAGE1_DIR}" "${STAGE2_K2_DIR}" "${STAGE2_K3_DIR}"

# 1. Pre-download Qwen/Qwen2.5-3B
python -c "
from huggingface_hub import snapshot_download
snapshot_download('${MODEL}')
print('[init] Snapshot ready for ${MODEL}')
"

HF_ARGS=()
if [[ "${USE_HF}" -eq 1 ]]; then
    HF_ARGS=(--hf_repo "${HF_REPO}")
fi

# 2. Sync or generate on-policy 15k dataset & 32k draft vocab
if [[ "${USE_HF}" -eq 1 && ! -f "${DATA_PATH}" ]]; then
    python tools/hf_sync.py --action download --repo "${HF_REPO}" --local_path "${DATA_PATH}" || true
fi
if [[ "${USE_HF}" -eq 1 && ! -f "${VOCAB_PATH}" ]]; then
    python tools/hf_sync.py --action download --repo "${HF_REPO}" --local_path "${VOCAB_PATH}" || true
fi

if [[ ! -f "${DATA_PATH}" ]]; then
    echo "[data] Generating ${DATA_PATH} across 2x T4 (batch_size=16 for 15GB VRAM safety)..."
    CUDA_VISIBLE_DEVICES=0 SHARD_IDX=0 NUM_SHARDS=2 python generate_onpolicy.py \
        --model "${MODEL}" --out "data/onpolicy_3b_15k_s0.pt" \
        --num_samples 15000 --batch_size 16 --max_new_tokens 256 --temperature 0.2 \
        > "${LOG_DIR}/gen_3b_s0.log" 2>&1 &
    PID0=$!
    CUDA_VISIBLE_DEVICES=1 SHARD_IDX=1 NUM_SHARDS=2 python generate_onpolicy.py \
        --model "${MODEL}" --out "data/onpolicy_3b_15k_s1.pt" \
        --num_samples 15000 --batch_size 16 --max_new_tokens 256 --temperature 0.2 \
        > "${LOG_DIR}/gen_3b_s1.log" 2>&1 &
    PID1=$!
    wait "${PID0}" "${PID1}"

    python -c "
import torch
s0 = torch.load('data/onpolicy_3b_15k_s0.pt', map_location='cpu')
s1 = torch.load('data/onpolicy_3b_15k_s1.pt', map_location='cpu')
pad_id = s0['pad_token_id']
max_len = max(s0['sequences'].shape[1], s1['sequences'].shape[1])
def pad_to(t, target_len):
    if t.shape[1] == target_len:
        return t
    pad = torch.full((t.shape[0], target_len - t.shape[1]), pad_id, dtype=t.dtype)
    return torch.cat([t, pad], dim=1)
seqs = torch.cat([pad_to(s0['sequences'], max_len), pad_to(s1['sequences'], max_len)], dim=0)
lens = torch.cat([s0['seq_lens'], s1['seq_lens']], dim=0)
torch.save({
    'sequences': seqs,
    'seq_lens': lens,
    'vocab_size': s0['vocab_size'],
    'pad_token_id': pad_id,
    'model_name': s0['model_name'],
    'num_samples': seqs.shape[0],
}, '${DATA_PATH}')
print(f'[data] Merged {seqs.shape[0]} sequences into ${DATA_PATH}')
"
    rm -f data/onpolicy_3b_15k_s0.pt data/onpolicy_3b_15k_s1.pt
    if [[ "${USE_HF}" -eq 1 ]]; then
        python tools/hf_sync.py --action upload --repo "${HF_REPO}" --local_path "${DATA_PATH}"
    fi
fi

if [[ ! -f "${VOCAB_PATH}" ]]; then
    echo "[vocab] Building ${VOCAB_PATH} (descending frequency order)..."
    python tools/build_draft_vocab.py --data "${DATA_PATH}" --out "${VOCAB_PATH}" --v_d 32768 --model "${MODEL}"
    if [[ "${USE_HF}" -eq 1 ]]; then
        python tools/hf_sync.py --action upload --repo "${HF_REPO}" --local_path "${VOCAB_PATH}"
    fi
fi

# 3. Stage 1: v4.2 1-step Tail Control (5000 steps)
if [[ "${USE_HF}" -eq 1 && ! -f "${STAGE1_DIR}/last.pt" ]]; then
    python tools/hf_sync.py --action download --repo "${HF_REPO}" --local_path "${STAGE1_DIR}/last.pt" || true
fi
if [[ ! -f "${STAGE1_DIR}/last.pt" ]]; then
    echo "[stage1] Training v4.2 1-step Tail Control..."
    CUDA_VISIBLE_DEVICES=0 python train.py \
        --model "${MODEL}" \
        --data "${DATA_PATH}" \
        --batch_size 2 \
        --grad_accum 4 \
        --loss_chunk_anchors 2 \
        --steps 5000 \
        --slice_mode tail \
        "${HF_ARGS[@]}" \
        --out "${STAGE1_DIR}" \
        2>&1 | tee "${LOG_DIR}/stage1_3b_v42.log"
fi

# 4. Stage 2: --freeze_pass1 K=2 w5 vs K=3 w5 in parallel on GPU 0 & GPU 1 (3000 steps)
if [[ "${USE_HF}" -eq 1 && ! -f "${STAGE2_K2_DIR}/last.pt" ]]; then
    python tools/hf_sync.py --action download --repo "${HF_REPO}" --local_path "${STAGE2_K2_DIR}/last.pt" || true
fi
if [[ "${USE_HF}" -eq 1 && ! -f "${STAGE2_K3_DIR}/last.pt" ]]; then
    python tools/hf_sync.py --action download --repo "${HF_REPO}" --local_path "${STAGE2_K3_DIR}/last.pt" || true
fi

PIDS=()
if [[ ! -f "${STAGE2_K2_DIR}/last.pt" ]]; then
    echo "[stage2] Launching K=2 w5 on GPU 0..."
    CUDA_VISIBLE_DEVICES=0 python train.py \
        --model "${MODEL}" \
        --data "${DATA_PATH}" \
        --resume "${STAGE1_DIR}/last.pt" \
        --freeze_pass1 \
        --num_draft_steps 2 \
        --pass2_layers 1 \
        --refine_bottleneck 256 \
        --pass2_mode bfork \
        --fork_k 2 \
        --pass2_w 5 \
        --batch_size 2 \
        --grad_accum 4 \
        --loss_chunk_anchors 2 \
        --steps 3000 \
        --slice_mode tail \
        "${HF_ARGS[@]}" \
        --out "${STAGE2_K2_DIR}" \
        > "${LOG_DIR}/stage2_3b_k2_w5.log" 2>&1 &
    PIDS+=($!)
fi

if [[ ! -f "${STAGE2_K3_DIR}/last.pt" ]]; then
    echo "[stage2] Launching K=3 w5 on GPU 1..."
    CUDA_VISIBLE_DEVICES=1 python train.py \
        --model "${MODEL}" \
        --data "${DATA_PATH}" \
        --resume "${STAGE1_DIR}/last.pt" \
        --freeze_pass1 \
        --num_draft_steps 2 \
        --pass2_layers 1 \
        --refine_bottleneck 256 \
        --pass2_mode bfork \
        --fork_k 3 \
        --pass2_w 5 \
        --batch_size 2 \
        --grad_accum 4 \
        --loss_chunk_anchors 2 \
        --steps 3000 \
        --slice_mode tail \
        "${HF_ARGS[@]}" \
        --out "${STAGE2_K3_DIR}" \
        > "${LOG_DIR}/stage2_3b_k3_w5.log" 2>&1 &
    PIDS+=($!)
fi

if [[ ${#PIDS[@]} -gt 0 ]]; then
    wait "${PIDS[@]}"
fi

# 5. Uncontended benchmark.py (32k & 16k + D-Loop K=1 override)
echo "[bench] Running uncontended benchmark.py on GPU 0..."
CUDA_VISIBLE_DEVICES=0 python benchmark.py --model "${MODEL}" --checkpoint "${STAGE2_K2_DIR}/last.pt" \
    --draft_vocab "${VOCAB_PATH}" --max_draft_vocab 32768 --q_a 16 --tree_mode tree \
    2>&1 | tee "${LOG_DIR}/bench_3b_k2_32k.log"

CUDA_VISIBLE_DEVICES=0 python benchmark.py --model "${MODEL}" --checkpoint "${STAGE2_K2_DIR}/last.pt" \
    --draft_vocab "${VOCAB_PATH}" --max_draft_vocab 16384 --q_a 16 --tree_mode tree \
    2>&1 | tee "${LOG_DIR}/bench_3b_k2_16k.log"

CUDA_VISIBLE_DEVICES=0 python benchmark.py --model "${MODEL}" --checkpoint "${STAGE2_K2_DIR}/last.pt" \
    --draft_vocab "${VOCAB_PATH}" --max_draft_vocab 16384 --q_a 16 --tree_mode tree --fork_k_override 1 \
    2>&1 | tee "${LOG_DIR}/bench_3b_k2_16k_dloop1.log"

# 6. External evaluation
echo "[eval] Running tools/eval_external.py..."
CUDA_VISIBLE_DEVICES=0 python tools/eval_external.py \
    --model "${MODEL}" \
    --checkpoint "${STAGE2_K2_DIR}/last.pt" \
    --draft_vocab "${VOCAB_PATH}" \
    --suites humaneval,gsm8k,mtbench \
    --num_prompts 30 \
    --out_json "${LOG_DIR}/eval_3b_k2_w5.json"

CUDA_VISIBLE_DEVICES=0 python tools/eval_external.py \
    --model "${MODEL}" \
    --checkpoint "${STAGE2_K3_DIR}/last.pt" \
    --draft_vocab "${VOCAB_PATH}" \
    --suites humaneval,gsm8k,mtbench \
    --num_prompts 30 \
    --out_json "${LOG_DIR}/eval_3b_k3_w5.json"

# 7. Upload logs, JSONs, final checkpoints to HF (if enabled) and create backup zip
if [[ "${USE_HF}" -eq 1 ]]; then
    echo "[sync] Uploading artifacts to ${HF_REPO}..."
    for f in "${STAGE1_DIR}/last.pt" "${STAGE2_K2_DIR}/last.pt" "${STAGE2_K3_DIR}/last.pt" "${LOG_DIR}"/*.json "${LOG_DIR}"/*.log; do
        if [[ -f "${f}" ]]; then
            python tools/hf_sync.py --action upload --repo "${HF_REPO}" --local_path "${f}" || true
        fi
    done
fi

if [[ -d "/kaggle/working" ]]; then
    zip -r /kaggle/working/bfg_diff_3b_backup.zip "${LOG_DIR}" "${STAGE1_DIR}/last.pt" "${STAGE2_K2_DIR}/last.pt" "${STAGE2_K3_DIR}/last.pt" || true
fi
echo "[done] Qwen2.5-3B pipeline complete."
