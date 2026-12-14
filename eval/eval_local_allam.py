#!/usr/bin/env python3
"""Deterministic local MLX evaluator for Base ALLaM-7B vs Post-Trained ALLaM-7B-ArabRLVR.

Optimizations for 8 GB Apple Silicon M1:
  - Single-pass exact log-likelihood MCQ scoring on OALL/Arabic_EXAMS (matches lm-eval-harness; ~1.5s/q)
  - Streaming greedy decode with early stop right after `FINAL_ANSWER: <val>` (2x faster math eval)
  - Per-item incremental JSONL checkpointing with `--resume` support

Benchmarks (100% zero training leakage):
  1. arab_rlvr_test        - Held-out procedural ArabRLVR-Gym (seed_offset=900_000, 8 domains)
  2. arabic_gsm8k_verified - Real public HF IFM/Arabic-gsm8k_verified (main_test)
  3. armath_test           - Real public HF khalidalt/arMath (test)
  4. arabic_exams          - Real public HF OALL/Arabic_EXAMS (test, stratified logprob MCQ)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

from arab_rlvr.gym import DOMAINS, generate_split, verify_episode
from arab_rlvr.public_benchmarks import (
    load_arabic_exams_test,
    load_arabic_gsm8k_test,
    load_armath_test,
)
from arab_rlvr.verifiers import verify_exact_rational

FINAL_ANSWER_DONE_RE = re.compile(r"FINAL_ANSWER\s*[:=]\s*[^\n]+\n", flags=re.IGNORECASE)


def _chat_prompt(tokenizer: Any, user_text: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


def _score_mcq_logprob(model: Any, tokenizer: Any, prompt_text: str) -> tuple[str, dict[str, float]]:
    """Exact single-forward-pass log-likelihood over choices A/B/C/D (standard lm-eval method)."""
    prompt_ids = tokenizer.encode(prompt_text)
    x = mx.array([prompt_ids])
    logits = model(x)
    last_logits = logits[0, -1, :]
    log_probs = last_logits - mx.logsumexp(last_logits)
    mx.eval(log_probs)

    scores: dict[str, float] = {}
    for letter in ("A", "B", "C", "D"):
        # Handle tokenizer leading-space or bare-letter token IDs cleanly
        cands = []
        for s in (letter, f" {letter}"):
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                cands.append(float(log_probs[ids[0]].item()))
            elif ids:
                cands.append(float(log_probs[ids[-1]].item()))
        scores[letter] = max(cands) if cands else -1e9
    best = max(scores.items(), key=lambda kv: kv[1])[0]
    return best, scores


def _load_ckpt(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["id"]] = r
    return out


def run_eval(
    *,
    model_path: str,
    adapter_path: str | None,
    tag: str,
    out_dir: Path,
    rlvr_per_domain: int = 5,
    gsm8k_limit: int = 40,
    armath_limit: int = 40,
    exams_limit: int = 120,
    max_tokens: int = 280,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / f"ckpt_{tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Eval:{tag}] Loading model={model_path} adapter={adapter_path or 'NONE'}...", flush=True)
    model, tokenizer = load(model_path, adapter_path=adapter_path)
    sampler = make_sampler(temp=0.0)

    def _gen(user_text: str, mt: int = max_tokens, stop_on_final: bool = True) -> tuple[str, float]:
        prompt = _chat_prompt(tokenizer, user_text)
        t0 = time.perf_counter()
        chunks: list[str] = []
        text = ""
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=mt, sampler=sampler):
            chunks.append(resp.text)
            text = "".join(chunks)
            if stop_on_final and FINAL_ANSWER_DONE_RE.search(text):
                break
        return text.strip(), round(time.perf_counter() - t0, 2)

    # 1. Public OALL/Arabic_EXAMS first (fast 1-pass logprob -> immediate signal in ~2-3 min!)
    exams_items = load_arabic_exams_test(120)[:exams_limit]
    exams_ckpt_path = ckpt_dir / "arabic_exams.jsonl"
    exams_done = _load_ckpt(exams_ckpt_path)
    print(f"[Eval:{tag}] 1/4 Public OALL/Arabic_EXAMS logprob MCQ ({len(exams_items)} qs, cached={len(exams_done)})...", flush=True)
    with exams_ckpt_path.open("a", encoding="utf-8") as fh:
        for idx, item in enumerate(exams_items, 1):
            if item["id"] in exams_done:
                continue
            user_q = (
                f"السؤال ({item['subject']}):\n{item['question']}\n"
                f"A) {item['A']}\nB) {item['B']}\nC) {item['C']}\nD) {item['D']}\n"
                "أجب بحرف الخيار الصحيح فقط (A أو B أو C أو D):"
            )
            prompt = _chat_prompt(tokenizer, user_q) + " "
            t0 = time.perf_counter()
            pred, scores = _score_mcq_logprob(model, tokenizer, prompt)
            dt = round(time.perf_counter() - t0, 2)
            row = {
                "id": item["id"],
                "subject": item["subject"],
                "passed": pred == item["answer"],
                "extracted": pred,
                "expected": item["answer"],
                "latency_s": dt,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            exams_done[item["id"]] = row
            mx.clear_cache()
            if idx % 20 == 0 or idx == len(exams_items):
                cur = sum(1 for r in exams_done.values() if r["passed"])
                print(f"  [Arabic_EXAMS] {len(exams_done):03d}/{len(exams_items):03d} | pass={cur}/{len(exams_done)} ({_pct(cur, len(exams_done))}%)", flush=True)
    exams_rows = [exams_done[x["id"]] for x in exams_items]

    # 2. Held-out procedural ArabRLVR-Test (seed_offset=900_000 -> mathematically disjoint from train!)
    rlvr_eps = generate_split(per_domain=rlvr_per_domain, seed_offset=900_000)
    rlvr_ckpt_path = ckpt_dir / "arab_rlvr_test.jsonl"
    rlvr_done = _load_ckpt(rlvr_ckpt_path)
    print(f"[Eval:{tag}] 2/4 Held-out ArabRLVR-Test ({len(rlvr_eps)} episodes across 8 domains, cached={len(rlvr_done)})...", flush=True)
    with rlvr_ckpt_path.open("a", encoding="utf-8") as fh:
        for idx, ep in enumerate(rlvr_eps, 1):
            if ep.id in rlvr_done:
                continue
            resp, dt = _gen(ep.prompt, mt=max_tokens, stop_on_final=(ep.verifier_type == "exact"))
            vres = verify_episode(ep, resp)
            row = {
                "id": ep.id,
                "domain": ep.domain,
                "passed": vres.passed,
                "extracted": vres.extracted,
                "expected": ep.expected if ep.verifier_type == "exact" else "ifeval",
                "latency_s": dt,
                "response": resp,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            rlvr_done[ep.id] = row
            mx.clear_cache()
            if len(rlvr_done) % 5 == 0 or len(rlvr_done) == len(rlvr_eps):
                cur = sum(1 for r in rlvr_done.values() if r["passed"])
                print(f"  [ArabRLVR-Test] {len(rlvr_done):03d}/{len(rlvr_eps):03d} | pass={cur}/{len(rlvr_done)} ({_pct(cur, len(rlvr_done))}%) | last={dt}s", flush=True)
    rlvr_rows = [rlvr_done[ep.id] for ep in rlvr_eps]
    rlvr_by_dom: dict[str, list[bool]] = {d: [] for d in DOMAINS}
    for r in rlvr_rows:
        rlvr_by_dom[r["domain"]].append(r["passed"])

    # 3. Real Public IFM/Arabic-gsm8k_verified (main_test)
    gsm_items = load_arabic_gsm8k_test(100)[:gsm8k_limit]
    gsm_ckpt_path = ckpt_dir / "arabic_gsm8k.jsonl"
    gsm_done = _load_ckpt(gsm_ckpt_path)
    print(f"[Eval:{tag}] 3/4 Public Arabic-GSM8K-Verified ({len(gsm_items)} qs, cached={len(gsm_done)})...", flush=True)
    with gsm_ckpt_path.open("a", encoding="utf-8") as fh:
        for idx, item in enumerate(gsm_items, 1):
            if item["id"] in gsm_done:
                continue
            user_q = (
                f"{item['question']}\n"
                "وضح خطوات الحل بالعربية خطوة بخطوة ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`."
            )
            resp, dt = _gen(user_q, mt=max_tokens, stop_on_final=True)
            vres = verify_exact_rational(resp, item["expected"])
            row = {
                "id": item["id"],
                "passed": vres.passed,
                "extracted": vres.extracted,
                "expected": item["expected"],
                "latency_s": dt,
                "response": resp,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            gsm_done[item["id"]] = row
            mx.clear_cache()
            if len(gsm_done) % 5 == 0 or len(gsm_done) == len(gsm_items):
                cur = sum(1 for r in gsm_done.values() if r["passed"])
                print(f"  [Arabic-GSM8K] {len(gsm_done):03d}/{len(gsm_items):03d} | pass={cur}/{len(gsm_done)} ({_pct(cur, len(gsm_done))}%) | last={dt}s", flush=True)
    gsm_rows = [gsm_done[x["id"]] for x in gsm_items]

    # 4. Real Public khalidalt/arMath (test)
    armath_items = load_armath_test(100)[:armath_limit]
    armath_ckpt_path = ckpt_dir / "armath_test.jsonl"
    armath_done = _load_ckpt(armath_ckpt_path)
    print(f"[Eval:{tag}] 4/4 Public ArMATH ({len(armath_items)} qs, cached={len(armath_done)})...", flush=True)
    with armath_ckpt_path.open("a", encoding="utf-8") as fh:
        for idx, item in enumerate(armath_items, 1):
            if item["id"] in armath_done:
                continue
            user_q = (
                f"{item['question']}\n"
                "وضح خطوات الحل بالعربية بإيجاز ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`."
            )
            resp, dt = _gen(user_q, mt=200, stop_on_final=True)
            vres = verify_exact_rational(resp, item["expected"])
            row = {
                "id": item["id"],
                "passed": vres.passed,
                "extracted": vres.extracted,
                "expected": item["expected"],
                "latency_s": dt,
                "response": resp,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            armath_done[item["id"]] = row
            mx.clear_cache()
            if len(armath_done) % 5 == 0 or len(armath_done) == len(armath_items):
                cur = sum(1 for r in armath_done.values() if r["passed"])
                print(f"  [ArMATH]       {len(armath_done):03d}/{len(armath_items):03d} | pass={cur}/{len(armath_done)} ({_pct(cur, len(armath_done))}%) | last={dt}s", flush=True)
    armath_rows = [armath_done[x["id"]] for x in armath_items]

    rlvr_ok = sum(1 for r in rlvr_rows if r["passed"])
    gsm_ok = sum(1 for r in gsm_rows if r["passed"])
    armath_ok = sum(1 for r in armath_rows if r["passed"])
    exams_ok = sum(1 for r in exams_rows if r["passed"])

    summary = {
        "tag": tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": model_path,
        "adapter_path": adapter_path,
        "benchmarks": {
            "arab_rlvr_test": {
                "passed": rlvr_ok,
                "total": len(rlvr_rows),
                "pct": _pct(rlvr_ok, len(rlvr_rows)),
                "by_domain": {
                    d: {
                        "passed": sum(vals),
                        "total": len(vals),
                        "pct": _pct(sum(vals), len(vals)),
                    }
                    for d, vals in rlvr_by_dom.items()
                },
            },
            "arabic_gsm8k_verified": {
                "passed": gsm_ok,
                "total": len(gsm_rows),
                "pct": _pct(gsm_ok, len(gsm_rows)),
            },
            "armath_test": {
                "passed": armath_ok,
                "total": len(armath_rows),
                "pct": _pct(armath_ok, len(armath_rows)),
            },
            "arabic_exams": {
                "passed": exams_ok,
                "total": len(exams_rows),
                "pct": _pct(exams_ok, len(exams_rows)),
            },
        },
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
    }

    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SUMMARY:", tag, "===", flush=True)
    print(json.dumps(summary["benchmarks"], ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate local MLX ALLaM-7B across 4 Arabic benchmarks.")
    parser.add_argument("--model", default="ahmedandaloes/ALLaM-7B-Instruct-MLX-4bit")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-dir", default="./results_allam_rlvr")
    parser.add_argument("--rlvr-per-domain", type=int, default=5)
    parser.add_argument("--gsm8k-limit", type=int, default=40)
    parser.add_argument("--armath-limit", type=int, default=40)
    parser.add_argument("--exams-limit", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=280)
    args = parser.parse_args()

    run_eval(
        model_path=args.model,
        adapter_path=args.adapter_path,
        tag=args.tag,
        out_dir=Path(args.out_dir).resolve(),
        rlvr_per_domain=args.rlvr_per_domain,
        gsm8k_limit=args.gsm8k_limit,
        armath_limit=args.armath_limit,
        exams_limit=args.exams_limit,
        max_tokens=args.max_tokens,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
