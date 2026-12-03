#!/usr/bin/env python3
"""Standard external benchmark suite (HumanEval / GSM8K / MT-Bench) for BFG-Diff."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

# Ensure repo root is on sys.path when invoked as `python tools/eval_external.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark import GraphedCausalRunner
from model import prepare_v3, setup_tokenizer
from sampler import StaticDraftEngine, generate_speculative_v3


def load_suite_prompts(suite: str, num_prompts: int) -> List[str]:
    """Load deterministic slice of prompts from Hugging Face datasets."""
    s = suite.strip().lower()
    if s not in ("humaneval", "gsm8k", "mtbench"):
        raise ValueError(f"Unknown suite '{suite}'. Supported: humaneval, gsm8k, mtbench")

    prompts: List[str] = []
    try:
        from datasets import load_dataset
    except Exception as exc:
        print(f"[eval_external] datasets unavailable ({exc}); using deterministic fallback prompts for {s}")
        return [f"Write a short {s} response for prompt {i + 1}." for i in range(num_prompts)]

    try:
        if s == "humaneval":
            ds = load_dataset("openai/openai_humaneval", split="test")
            for row in ds.select(range(min(num_prompts, len(ds)))):
                prompts.append(row["prompt"])
        elif s == "gsm8k":
            ds = load_dataset("openai/gsm8k", "main", split="test")
            for row in ds.select(range(min(num_prompts, len(ds)))):
                prompts.append(f"Question: {row['question']}\nAnswer:")
        elif s == "mtbench":
            try:
                ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
                for row in ds.select(range(min(num_prompts, len(ds)))):
                    turns = row.get("turns") or row.get("prompt")
                    if isinstance(turns, list) and turns:
                        prompts.append(str(turns[0]))
                    else:
                        prompts.append(str(turns))
            except Exception as exc:
                print(f"[eval_external] mt_bench_prompts unavailable ({exc}); falling back to tatsu-lab/alpaca_eval")
                ds = load_dataset("tatsu-lab/alpaca_eval", split="eval")
                for row in ds.select(range(min(num_prompts, len(ds)))):
                    prompts.append(str(row["instruction"]))
    except Exception as exc:
        print(f"[eval_external] {s} dataset unavailable ({exc}); using deterministic fallback prompts")
        return [f"Write a short {s} response for prompt {i + 1}." for i in range(num_prompts)]

    return prompts


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate_suite(
    suite_name: str,
    prompts: List[str],
    tok: Any,
    base_model: torch.nn.Module,
    drafter: Any,
    mask_id: int,
    engine: StaticDraftEngine,
    graphed_runner: Optional[GraphedCausalRunner],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    use_cuda = device.type == "cuda"
    use_graph = use_cuda

    # 1. Unmeasured 2-prompt warmup
    warmup_prompts = prompts[: min(2, len(prompts))]
    for wp in warmup_prompts:
        inp = tok(wp, return_tensors="pt", truncation=True, max_length=512).to(device)
        _ = base_model.generate(
            **inp,
            max_new_tokens=min(16, args.canvas_len),
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        if graphed_runner is not None:
            _ = graphed_runner.generate(
                inp["input_ids"],
                max_new_tokens=min(16, args.canvas_len),
                eos_token_id=tok.eos_token_id,
            )
        _ = generate_speculative_v3(
            base_model,
            drafter,
            inp["input_ids"],
            mask_token_id=mask_id,
            max_new_tokens=min(16, args.canvas_len),
            temperature=0.0,
            eos_token_id=tok.eos_token_id,
            use_cuda_graph=use_graph,
            engine=engine,
            tree_mode=args.tree_mode,
            q_a=args.q_a,
        )

    # 2. Raw HF base_model.generate() baseline
    hf_tokens = 0
    hf_time = 0.0
    hf_refs: List[torch.Tensor] = []
    for p in prompts:
        inp = tok(p, return_tensors="pt", truncation=True, max_length=512).to(device)
        sync_device(device)
        t0 = time.perf_counter()
        out = base_model.generate(
            **inp,
            max_new_tokens=args.canvas_len,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        sync_device(device)
        dt = time.perf_counter() - t0
        gen = out[0, inp["input_ids"].shape[1] :]
        hf_tokens += int(gen.numel())
        hf_time += dt
        hf_refs.append(gen.cpu())
    hf_tps = hf_tokens / max(hf_time, 1e-6)

    # 3. GraphedCausalRunner (Q=1) baseline
    q1_tokens = 0
    q1_time = 0.0
    q1_ttfts: List[float] = []
    q1_step_ms: List[float] = []
    if graphed_runner is not None:
        for p in prompts:
            inp = tok(p, return_tensors="pt", truncation=True, max_length=512).to(device)
            sync_device(device)
            t0 = time.perf_counter()
            out_ids, g_stats = graphed_runner.generate(
                inp["input_ids"],
                max_new_tokens=args.canvas_len,
                eos_token_id=tok.eos_token_id,
            )
            sync_device(device)
            dt = time.perf_counter() - t0
            q1_tokens += int(out_ids.shape[1] - inp["input_ids"].shape[1])
            q1_time += dt
            if "ttft_ms" in g_stats:
                q1_ttfts.append(float(g_stats["ttft_ms"]))
            if "step_ms_list" in g_stats:
                q1_step_ms.extend(float(x) for x in g_stats["step_ms_list"])
    q1_tps = q1_tokens / max(q1_time, 1e-6) if q1_time > 0 else hf_tps

    # 4. BFG-Diff speculative engine
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    spec_tokens = 0
    spec_time = 0.0
    spec_steps = 0
    spec_ttfts: List[float] = []
    spec_step_ms: List[float] = []
    acc_counts = [0, 0, 0, 0]
    acc_totals = [0, 0, 0, 0]
    exact_matches = 0
    max_div_margin = 0.0

    for idx, p in enumerate(prompts):
        inp = tok(p, return_tensors="pt", truncation=True, max_length=512).to(device)
        p_len = inp["input_ids"].shape[1]
        sync_device(device)
        t0 = time.perf_counter()
        out_ids, stats = generate_speculative_v3(
            base_model,
            drafter,
            inp["input_ids"],
            mask_token_id=mask_id,
            max_new_tokens=args.canvas_len,
            temperature=0.0,
            eos_token_id=tok.eos_token_id,
            use_cuda_graph=use_graph,
            engine=engine,
            tree_mode=args.tree_mode,
            q_a=args.q_a,
        )
        sync_device(device)
        dt = time.perf_counter() - t0

        gen = out_ids[0, p_len:].cpu()
        spec_tokens += int(gen.numel())
        spec_time += dt
        p_steps = int(stats.get("steps", stats.get("n_steps", 0)))
        spec_steps += p_steps
        if "ttft_ms" in stats:
            spec_ttfts.append(float(stats["ttft_ms"]))
        if "step_ms_list" in stats:
            spec_step_ms.extend(float(x) for x in stats["step_ms_list"])

        for k in range(4):
            acc_counts[k] += float(stats.get(f"a_plus_{k + 1}", 0.0)) * max(1, p_steps)
            acc_totals[k] += max(1, p_steps)

        ref = hf_refs[idx]
        min_len = min(gen.numel(), ref.numel())
        if gen.numel() == ref.numel() and torch.equal(gen, ref):
            exact_matches += 1
        elif min_len > 0:
            diff_pos = (gen[:min_len] != ref[:min_len]).nonzero(as_tuple=False)
            if diff_pos.numel() > 0:
                pos0 = int(diff_pos[0].item())
                ctx = torch.cat([inp["input_ids"][0].cpu(), ref[:pos0]]).unsqueeze(0).to(device)
                logits = base_model(ctx).logits[0, -1].float()
                top2 = logits.topk(2).values
                margin = float((top2[0] - top2[1]).item())
                max_div_margin = max(max_div_margin, margin)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if use_cuda else 0.0
    )
    spec_tps = spec_tokens / max(spec_time, 1e-6)
    alpha = spec_tokens / max(spec_steps, 1)
    tpot_ms = (spec_time * 1000.0) / max(spec_tokens, 1)
    mean_ttft = sum(spec_ttfts) / max(len(spec_ttfts), 1)
    q1_mean_ttft = sum(q1_ttfts) / max(len(q1_ttfts), 1)
    a_rates = [
        (100.0 * acc_counts[k] / acc_totals[k]) if acc_totals[k] > 0 else 0.0
        for k in range(4)
    ]

    return {
        "suite": suite_name,
        "num_prompts": len(prompts),
        "hf_tps": hf_tps,
        "q1_tps": q1_tps,
        "q1_ttft_ms": q1_mean_ttft,
        "q1_p50_ms": percentile(q1_step_ms, 50),
        "q1_p99_ms": percentile(q1_step_ms, 99),
        "bfg_tps": spec_tps,
        "speedup_vs_q1": spec_tps / max(q1_tps, 1e-6),
        "speedup_vs_hf": spec_tps / max(hf_tps, 1e-6),
        "alpha": alpha,
        "a1": a_rates[0],
        "a2": a_rates[1],
        "a3": a_rates[2],
        "a4": a_rates[3],
        "ttft_ms": mean_ttft,
        "tpot_ms": tpot_ms,
        "p50_step_ms": percentile(spec_step_ms, 50),
        "p99_step_ms": percentile(spec_step_ms, 99),
        "peak_vram_mb": peak_vram_mb,
        "exact_match_pct": 100.0 * exact_matches / max(len(prompts), 1),
        "max_div_margin": max_div_margin,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="External benchmark suite (HumanEval, GSM8K, MT-Bench)")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--suites", default="humaneval,gsm8k,mtbench")
    parser.add_argument("--num_prompts", type=int, default=30)
    parser.add_argument("--canvas_len", type=int, default=128)
    parser.add_argument("--q_a", type=int, default=16)
    parser.add_argument("--tree_mode", default="tree")
    parser.add_argument("--draft_vocab", default=None)
    parser.add_argument("--max_draft_vocab", type=int, default=None)
    parser.add_argument("--fork_k_override", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out_json", default=None)
    args = parser.parse_args()

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tok, mask_id = setup_tokenizer(args.model)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False) if args.checkpoint else {}
    arch = ck.get("arch", {})

    draft_vocab_tensor = None
    if args.draft_vocab:
        dv_data = torch.load(args.draft_vocab, map_location="cpu", weights_only=False)
        if isinstance(dv_data, dict):
            draft_vocab_tensor = dv_data.get("draft_vocab_ids", dv_data.get("token_ids"))
        else:
            draft_vocab_tensor = dv_data
        if draft_vocab_tensor.numel() > 1 and bool((draft_vocab_tensor[:-1] <= draft_vocab_tensor[1:]).all()):
            print("[eval_external] warning: loaded draft_vocab tensor is sorted ascending by token ID; expected descending by frequency.")
        if args.max_draft_vocab is not None and draft_vocab_tensor.numel() > args.max_draft_vocab:
            draft_vocab_tensor = draft_vocab_tensor[: args.max_draft_vocab]

    base_model, drafter, tok, mask_id = prepare_v3(
        args.model,
        device=device.type,
        dtype=dtype,
        k_layers=arch.get("k_layers", 4),
        drafter_r=arch.get("r", arch.get("drafter_r", 32)),
        drafter_alpha=arch.get("alpha", arch.get("drafter_alpha", 64.0)),
        num_draft_steps=arch.get("num_draft_steps", 1),
        soft_topk=arch.get("soft_topk", 4),
        pass2_layers=arch.get("pass2_layers", 1),
        refine_bottleneck=arch.get("refine_bottleneck", 256),
        pass2_mode=arch.get("pass2_mode", "soft"),
        fork_k=args.fork_k_override if args.fork_k_override is not None else arch.get("fork_k", 3),
        pass2_w=arch.get("pass2_w", None),
    )
    sd = ck.get("drafter_state_dict", ck.get("drafter"))
    if sd is not None:
        drafter.load_state_dict(sd, strict=False)
        print(f"[eval_external] Loaded {len(sd)} drafter tensors from {args.checkpoint}.")
    drafter.merge_ghost_weights(dtype=dtype)
    base_model = base_model.to(device).eval()
    drafter = drafter.to(device).eval()

    engine = StaticDraftEngine(
        base_model,
        drafter,
        max_len=1024,
        batch_size=1,
        v_tokens=7,
        q_a=args.q_a,
        device=device.type,
        dtype=dtype,
        use_cuda_graph=(device.type == "cuda"),
        draft_vocab_ids=draft_vocab_tensor.to(device) if draft_vocab_tensor is not None else None,
    )
    if device.type == "cuda":
        engine.capture_cuda_graphs(mask_id)
    graphed_runner = GraphedCausalRunner(base_model, max_len=1024, device=device.type, dtype=dtype) if device.type == "cuda" else None

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    results: List[Dict[str, Any]] = []
    for suite in suites:
        prompts = load_suite_prompts(suite, args.num_prompts)
        res = evaluate_suite(
            suite, prompts, tok, base_model, drafter, mask_id, engine, graphed_runner, args, device
        )
        results.append(res)

    print("\n| Suite | N | HF TPS | Q=1 TPS | BFG TPS (vs Q=1 / vs HF) | Alpha | A_+1 / A_+2 / A_+3 / A_+4 | TTFT (Q=1) | TPOT | P50/P99 Step | VRAM | Exact Match (Max Margin) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['suite']} | {r['num_prompts']} | {r['hf_tps']:.1f} | {r['q1_tps']:.1f} | "
            f"{r['bfg_tps']:.1f} ({r['speedup_vs_q1']:.2f}x / {r['speedup_vs_hf']:.2f}x) | {r['alpha']:.2f} | "
            f"{r['a1']:.1f} / {r['a2']:.1f} / {r['a3']:.1f} / {r['a4']:.1f}% | "
            f"{r['ttft_ms']:.2f} ms ({r['q1_ttft_ms']:.2f}) | {r['tpot_ms']:.2f} ms | "
            f"{r['p50_step_ms']:.1f} / {r['p99_step_ms']:.1f} ms | {r['peak_vram_mb']:.1f} MB | "
            f"{r['exact_match_pct']:.1f}% (<={r['max_div_margin']:.4f}) |"
        )

    if results:
        n = len(results)
        macro = {
            "bfg_tps": sum(r["bfg_tps"] for r in results) / n,
            "q1_tps": sum(r["q1_tps"] for r in results) / n,
            "hf_tps": sum(r["hf_tps"] for r in results) / n,
            "speedup_vs_q1": sum(r["speedup_vs_q1"] for r in results) / n,
            "speedup_vs_hf": sum(r["speedup_vs_hf"] for r in results) / n,
            "alpha": sum(r["alpha"] for r in results) / n,
            "exact_match_pct": sum(r["exact_match_pct"] for r in results) / n,
        }
        print(
            f"\nMacro-average ({n} suites): BFG {macro['bfg_tps']:.1f} TPS "
            f"({macro['speedup_vs_q1']:.2f}x vs Q=1, {macro['speedup_vs_hf']:.2f}x vs HF), "
            f"alpha={macro['alpha']:.2f}, exact_match={macro['exact_match_pct']:.1f}%"
        )

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"results": results}, indent=2))
        print(f"Saved JSON results to {out_path}")


if __name__ == "__main__":
    main()
