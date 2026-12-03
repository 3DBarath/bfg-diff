#!/usr/bin/env bash
set -euo pipefail

# Resumable, RAM-safe 2x T4 Kaggle pipeline for Qwen/Qwen2.5-3B (0.593% PEFT).
# Usage:
#   bash scripts/kaggle_3b_pipeline.sh [--stage data|v42|v52b|eval|all]

STAGE="all"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stage)
            STAGE="${2:-}"
            shift 2
            ;;
        --stage=*)
            STAGE="${1#*=}"
            shift
            ;;
        -h|--help)
            echo "Usage: bash scripts/kaggle_3b_pipeline.sh [--stage data|v42|v52b|eval|all]"
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

case "${STAGE}" in
    data|v42|v52b|eval|all) ;;
    *)
        echo "[ERROR] Invalid --stage '${STAGE}'. Must be one of: data, v42, v52b, eval, all" >&2
        exit 1
        ;;
esac

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

HF_REPO="${HF_REPO:-3DBarath/bfg-diff-ckpts}"
MODEL="Qwen/Qwen2.5-3B"
NUM_SEQS="${NUM_SEQS:-6000}"
STEPS_V42="${STEPS_V42:-3000}"
STEPS_V52B="${STEPS_V52B:-2000}"

DATA_PATH="data/onpolicy_3b_${NUM_SEQS}.pt"
VOCAB_PATH="data/draft_vocab_32k_3b.pt"
STAGE1_DIR="runs/bfg_v42_tail_3b"
STAGE2_K2_DIR="runs/bfg_v52b_3b_k2_w5"
LOG_DIR="runs/logs"

if [[ -z "${HF_TOKEN:-}" ]]; then
    echo "[init] HF_TOKEN not set; running in local-only mode (skipping HF Hub sync)."
    USE_HF=0
    HF_ARGS=()
else
    echo "[init] STAGE=${STAGE} HF_REPO=${HF_REPO} MODEL=${MODEL} NUM_SEQS=${NUM_SEQS}"
    USE_HF=1
    HF_ARGS=(--hf_repo "${HF_REPO}")
fi

mkdir -p data "${LOG_DIR}" "${STAGE1_DIR}" "${STAGE2_K2_DIR}"

hf_download() {
    local dest_in_repo="$1"
    local local_dir="$2"
    if [[ "${USE_HF}" -eq 1 ]]; then
        python tools/hf_sync.py --action download --repo "${HF_REPO}" --file "${local_dir}" --dest "${dest_in_repo}" || true
    fi
}

hf_upload() {
    local local_file="$1"
    local dest_in_repo="$2"
    if [[ "${USE_HF}" -eq 1 && -f "${local_file}" ]]; then
        python tools/hf_sync.py --action upload --repo "${HF_REPO}" --file "${local_file}" --dest "${dest_in_repo}" || true
    fi
}

monitor_pids() {
    local label="$1"
    local log_file="$2"
    shift 2
    local pids=("$@")
    local start_ts
    start_ts=$(date +%s)

    while true; do
        local any_alive=0
        for pid in "${pids[@]}"; do
            if kill -0 "${pid}" 2>/dev/null; then
                any_alive=1
                break
            fi
        done
        if [[ "${any_alive}" -eq 0 ]]; then
            break
        fi
        sleep 60
        local now_ts elapsed last_line
        now_ts=$(date +%s)
        elapsed=$((now_ts - start_ts))
        last_line=""
        if [[ -f "${log_file}" ]]; then
            last_line=$(tail -n 5 "${log_file}" | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -n 1 || true)
        fi
        echo "[${label}] elapsed=${elapsed}s | ${last_line:-running...}"
    done

    for pid in "${pids[@]}"; do
        wait "${pid}"
    done
}

ensure_snapshot() {
    python -c "
from huggingface_hub import snapshot_download
snapshot_download('${MODEL}')
print('[init] Snapshot ready for ${MODEL}')
"
}

run_stage_data() {
    ensure_snapshot

    if [[ ! -f "${DATA_PATH}" ]]; then
        hf_download "${DATA_PATH}" "."
    fi
    if [[ ! -f "${VOCAB_PATH}" ]]; then
        hf_download "${VOCAB_PATH}" "."
    fi

    if [[ ! -f "${DATA_PATH}" ]]; then
        local num_gpus=1
        if command -v nvidia-smi >/dev/null 2>&1; then
            num_gpus=$(nvidia-smi -L 2>/dev/null | wc -l || echo 1)
        fi

        if [[ "${num_gpus}" -ge 2 ]]; then
            echo "[data] Generating ${NUM_SEQS} sequences across 2x T4 (staggered 90s to avoid 29GB CPU RAM spike)..."
            CUDA_VISIBLE_DEVICES=0 SHARD_IDX=0 NUM_SHARDS=2 python generate_onpolicy.py \
                --model "${MODEL}" --out "data/onpolicy_3b_${NUM_SEQS}_s0.pt" \
                --num_samples "${NUM_SEQS}" --batch_size 16 --max_new_tokens 256 --temperature 0.2 \
                > "${LOG_DIR}/gen_3b_s0.log" 2>&1 &
            local pid0=$!

            echo "[data] Waiting 90s for GPU 0 model load to move to VRAM before launching GPU 1..."
            sleep 90

            CUDA_VISIBLE_DEVICES=1 SHARD_IDX=1 NUM_SHARDS=2 python generate_onpolicy.py \
                --model "${MODEL}" --out "data/onpolicy_3b_${NUM_SEQS}_s1.pt" \
                --num_samples "${NUM_SEQS}" --batch_size 16 --max_new_tokens 256 --temperature 0.2 \
                > "${LOG_DIR}/gen_3b_s1.log" 2>&1 &
            local pid1=$!

            monitor_pids "data" "${LOG_DIR}/gen_3b_s0.log" "${pid0}" "${pid1}"

            python -c "
import torch
s0 = torch.load('data/onpolicy_3b_${NUM_SEQS}_s0.pt', map_location='cpu')
s1 = torch.load('data/onpolicy_3b_${NUM_SEQS}_s1.pt', map_location='cpu')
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
            rm -f "data/onpolicy_3b_${NUM_SEQS}_s0.pt" "data/onpolicy_3b_${NUM_SEQS}_s1.pt"
        else
            echo "[data] Generating ${NUM_SEQS} sequences on GPU 0..."
            CUDA_VISIBLE_DEVICES=0 python generate_onpolicy.py \
                --model "${MODEL}" --out "${DATA_PATH}" \
                --num_samples "${NUM_SEQS}" --batch_size 16 --max_new_tokens 256 --temperature 0.2 \
                > "${LOG_DIR}/gen_3b.log" 2>&1 &
            local pid0=$!
            monitor_pids "data" "${LOG_DIR}/gen_3b.log" "${pid0}"
        fi

        hf_upload "${DATA_PATH}" "${DATA_PATH}"
    fi

    if [[ ! -f "${VOCAB_PATH}" ]]; then
        echo "[vocab] Building ${VOCAB_PATH} (descending frequency order)..."
        python tools/build_draft_vocab.py --data "${DATA_PATH}" --out "${VOCAB_PATH}" --v_d 32768 --model "${MODEL}" \
            > "${LOG_DIR}/vocab_3b.log" 2>&1
        hf_upload "${VOCAB_PATH}" "${VOCAB_PATH}"
    fi
}

run_stage_v42() {
    ensure_snapshot
    if [[ ! -f "${DATA_PATH}" ]]; then
        hf_download "${DATA_PATH}" "."
    fi
    if [[ ! -f "${STAGE1_DIR}/last.pt" ]]; then
        hf_download "bfg_v42_tail_3b/last.pt" "runs"
    fi

    local resume_args=()
    if [[ -f "${STAGE1_DIR}/last.pt" ]]; then
        echo "[v42] Auto-resuming from ${STAGE1_DIR}/last.pt"
        resume_args=(--resume "${STAGE1_DIR}/last.pt")
    fi

    echo "[v42] Training v4.2 1-step Tail Control (${STEPS_V42} steps) on GPU 0..."
    CUDA_VISIBLE_DEVICES=0 python train.py \
        --model "${MODEL}" \
        --data "${DATA_PATH}" \
        "${resume_args[@]}" \
        --batch_size 2 \
        --grad_accum 4 \
        --loss_chunk_anchors 2 \
        --steps "${STEPS_V42}" \
        --save_every 500 \
        --slice_mode tail \
        "${HF_ARGS[@]}" \
        --out "${STAGE1_DIR}" \
        > "${LOG_DIR}/stage1_3b_v42.log" 2>&1 &
    local pid=$!
    monitor_pids "v42" "${LOG_DIR}/stage1_3b_v42.log" "${pid}"
    hf_upload "${STAGE1_DIR}/last.pt" "bfg_v42_tail_3b/last.pt"
}

run_stage_v52b() {
    ensure_snapshot
    if [[ ! -f "${DATA_PATH}" ]]; then
        hf_download "${DATA_PATH}" "."
    fi
    if [[ ! -f "${STAGE1_DIR}/last.pt" ]]; then
        hf_download "bfg_v42_tail_3b/last.pt" "runs"
    fi
    if [[ ! -f "${STAGE2_K2_DIR}/last.pt" ]]; then
        hf_download "bfg_v52b_3b_k2_w5/last.pt" "runs"
    fi

    local init_ckpt="${STAGE1_DIR}/last.pt"
    if [[ -f "${STAGE2_K2_DIR}/last.pt" ]]; then
        init_ckpt="${STAGE2_K2_DIR}/last.pt"
    fi
    if [[ ! -f "${init_ckpt}" ]]; then
        echo "[ERROR] Missing Pass-1 checkpoint ${STAGE1_DIR}/last.pt for v5.2b stage." >&2
        exit 1
    fi

    echo "[v52b] Training v5.2b K=2 w5 (--freeze_pass1, ${STEPS_V52B} steps) from ${init_ckpt} on GPU 0..."
    CUDA_VISIBLE_DEVICES=0 python train.py \
        --model "${MODEL}" \
        --data "${DATA_PATH}" \
        --resume "${init_ckpt}" \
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
        --steps "${STEPS_V52B}" \
        --save_every 500 \
        --slice_mode tail \
        "${HF_ARGS[@]}" \
        --out "${STAGE2_K2_DIR}" \
        > "${LOG_DIR}/stage2_3b_k2_w5.log" 2>&1 &
    local pid=$!
    monitor_pids "v52b" "${LOG_DIR}/stage2_3b_k2_w5.log" "${pid}"
    hf_upload "${STAGE2_K2_DIR}/last.pt" "bfg_v52b_3b_k2_w5/last.pt"
}

run_stage_eval() {
    ensure_snapshot
    if [[ ! -f "${VOCAB_PATH}" ]]; then
        hf_download "${VOCAB_PATH}" "."
    fi
    if [[ ! -f "${STAGE1_DIR}/last.pt" ]]; then
        hf_download "bfg_v42_tail_3b/last.pt" "runs"
    fi
    if [[ ! -f "${STAGE2_K2_DIR}/last.pt" ]]; then
        hf_download "bfg_v52b_3b_k2_w5/last.pt" "runs"
    fi

    run_bench_if_needed() {
        local label="$1"
        local log_file="$2"
        shift 2
        if [[ -f "${log_file}" ]] && grep -q "BENCHMARK RESULTS" "${log_file}" 2>/dev/null; then
            echo "[${label}] Already completed (${log_file}); skipping."
            return 0
        fi
        CUDA_VISIBLE_DEVICES=0 python benchmark.py "$@" > "${log_file}" 2>&1 &
        monitor_pids "${label}" "${log_file}" $!
    }

    echo "[eval] Running benchmark.py suite on GPU 0..."
    run_bench_if_needed "bench-v42-32k" "${LOG_DIR}/bench_3b_v42_32k.log" \
        --model "${MODEL}" --checkpoint "${STAGE1_DIR}/last.pt" \
        --draft_vocab "${VOCAB_PATH}" --max_draft_vocab 32768 --q_a 16 --tree_mode tree

    run_bench_if_needed "bench-v42-16k" "${LOG_DIR}/bench_3b_v42_16k.log" \
        --model "${MODEL}" --checkpoint "${STAGE1_DIR}/last.pt" \
        --draft_vocab "${VOCAB_PATH}" --max_draft_vocab 16384 --q_a 16 --tree_mode tree

    run_bench_if_needed "bench-v52c-32k" "${LOG_DIR}/bench_3b_v52c_k2_32k.log" \
        --model "${MODEL}" --checkpoint "${STAGE2_K2_DIR}/last.pt" \
        --draft_vocab "${VOCAB_PATH}" --max_draft_vocab 32768 --q_a 16 --tree_mode tree

    run_bench_if_needed "bench-v52c-16k" "${LOG_DIR}/bench_3b_v52c_k2_16k.log" \
        --model "${MODEL}" --checkpoint "${STAGE2_K2_DIR}/last.pt" \
        --draft_vocab "${VOCAB_PATH}" --max_draft_vocab 16384 --q_a 16 --tree_mode tree

    run_bench_if_needed "bench-dloop-16k" "${LOG_DIR}/bench_3b_dloop_k1_16k.log" \
        --model "${MODEL}" --checkpoint "${STAGE2_K2_DIR}/last.pt" \
        --draft_vocab "${VOCAB_PATH}" --max_draft_vocab 16384 --q_a 16 --tree_mode tree --fork_k_override 1

    echo "[eval] Running tools/eval_external.py (--num_prompts 20)..."
    if [[ ! -f "${LOG_DIR}/eval_3b_v42.json" ]]; then
        CUDA_VISIBLE_DEVICES=0 python tools/eval_external.py \
            --model "${MODEL}" \
            --checkpoint "${STAGE1_DIR}/last.pt" \
            --draft_vocab "${VOCAB_PATH}" \
            --suites humaneval,gsm8k,mtbench \
            --num_prompts 20 \
            --out_json "${LOG_DIR}/eval_3b_v42.json" \
            > "${LOG_DIR}/eval_3b_v42.log" 2>&1 &
        monitor_pids "ext-v42" "${LOG_DIR}/eval_3b_v42.log" $!
    fi

    if [[ ! -f "${LOG_DIR}/eval_3b_v52c_k2_w5.json" ]]; then
        CUDA_VISIBLE_DEVICES=0 python tools/eval_external.py \
            --model "${MODEL}" \
            --checkpoint "${STAGE2_K2_DIR}/last.pt" \
            --draft_vocab "${VOCAB_PATH}" \
            --suites humaneval,gsm8k,mtbench \
            --num_prompts 20 \
            --out_json "${LOG_DIR}/eval_3b_v52c_k2_w5.json" \
            > "${LOG_DIR}/eval_3b_v52c_k2_w5.log" 2>&1 &
        monitor_pids "ext-v52c" "${LOG_DIR}/eval_3b_v52c_k2_w5.log" $!
    fi

    echo "[sync] Uploading logs and JSONs to ${HF_REPO}..."
    for f in "${LOG_DIR}"/*; do
        if [[ -f "${f}" ]]; then
            hf_upload "${f}" "logs/$(basename "${f}")"
        fi
    done

    if [[ -d "/kaggle/working" ]]; then
        zip -r /kaggle/working/bfg_diff_3b_backup.zip "${LOG_DIR}" "${STAGE1_DIR}/last.pt" "${STAGE2_K2_DIR}/last.pt" || true
    fi
}

case "${STAGE}" in
    data)
        run_stage_data
        ;;
    v42)
        run_stage_v42
        ;;
    v52b)
        run_stage_v52b
        ;;
    eval)
        run_stage_eval
        ;;
    all)
        run_stage_data
        run_stage_v42
        run_stage_v52b
        run_stage_eval
        ;;
esac

echo "[done] Qwen2.5-3B pipeline stage '${STAGE}' complete."
