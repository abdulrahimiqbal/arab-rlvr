#!/usr/bin/env python3
"""Evaluate HUMAIN's frontier `humain-m3-research-preview` (428B MoE, 1M ctx) on all 1,097 zero-leakage items.

Uses the exact same four test files as the Modal L40S open-weight evaluations:
  1. ArabRLVR-Test (160 held-out procedural episodes across 8 sovereign/math/Arabic domains)
  2. IFM/Arabic-gsm8k_verified (200 official test items)
  3. khalidalt/arMath (200 official test items)
  4. OALL/Arabic_EXAMS (all 537 official test items — greedy generative MCQ extraction; noted explicitly)

Checkpoints every completed item to JSONL immediately so runs are safely resumable.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arab_rlvr.cot_analyzer import analyze_cot_language
from arab_rlvr.gym import DOMAINS, Episode, verify_episode
from arab_rlvr.runner import DEFAULT_BASE_URL, call_humain_chat
from arab_rlvr.verifiers import verify_exact_rational

MODEL_ID = "humain-m3-research-preview"

ARABIC_LETTER_MAP = {
    "أ": "A",
    "ا": "A",
    "ب": "B",
    "ج": "C",
    "د": "D",
}


def load_env_if_present() -> None:
    if os.environ.get("HUMAIN_NODE_API_KEY"):
        return
    for candidate in (ROOT / ".env", ROOT.parent / ".env"):
        if candidate.exists():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v


def _pct(ok: int, n: int) -> float:
    return round(100.0 * ok / n, 2) if n else 0.0


def extract_mcq_letter(text: str) -> str:
    """Extract A/B/C/D from a generative MCQ answer cleanly."""
    if not text:
        return ""
    cleaned = text.strip()
    # 1. Explicit FINAL_ANSWER marker
    m = re.findall(r"FINAL_ANSWER\s*[:=]\s*[\*\`\s\(\[]*([A-Da-dأابجد])", cleaned, re.I)
    if m:
        ch = m[-1].upper()
        return ARABIC_LETTER_MAP.get(ch, ch)
    # 2. Explicit Arabic "الإجابة الصحيحة" marker
    m = re.findall(r"(?:الإجابة\s*(?:الصحيحة)?|الجواب|الخيار\s*الصحيح)\s*(?:هي|هو|:|=)?\s*[\*\`\s\(\[]*([A-Da-dأابجد])(?![A-Za-z])", cleaned, re.I)
    if m:
        ch = m[-1].upper()
        return ARABIC_LETTER_MAP.get(ch, ch)
    # 3. Last non-empty line standalone A/B/C/D or A) / (A)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for ln in reversed(lines[-3:]):
        m2 = re.search(r"(?:^|[\s\(\[\*`])([A-Da-d])(?:[\)\]\*`\.\:]|$)", ln)
        if m2:
            return m2.group(1).upper()
    # 4. Bare single Latin letter anywhere near the end
    m3 = re.findall(r"\b([A-D])\b", cleaned[-120:])
    if m3:
        return m3[-1]
    return ""


def call_once(prompt: str, *, max_tokens: int, model: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        resp_wrap = call_humain_chat(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            base_url=DEFAULT_BASE_URL,
            max_tokens=max_tokens,
            temperature=0.0,
            timeout_s=180.0,
            max_retries=4,
        )
        lat_ms = int(resp_wrap.get("latency_ms") or (time.perf_counter() - t0) * 1000)
        if not resp_wrap.get("ok"):
            return {
                "completion_id": "",
                "finish_reason": "error",
                "guardrail_blocked": False,
                "truncated": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_ms": lat_ms,
                "content": "",
                "reasoning_content": "",
                "cot_ar_ratio": None,
                "error": str(resp_wrap.get("error") or "unknown API error"),
            }
        resp = resp_wrap.get("data") or {}
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = (msg.get("content") or "").strip()
        reasoning = (msg.get("reasoning_content") or "").strip()
        finish = str(choice.get("finish_reason") or "")
        cid = str(resp.get("id") or "")
        usage = resp.get("usage") or {}
        refusal = str(msg.get("refusal") or "")
        blocked = (
            cid.startswith("chatcmpl-guardrail-")
            or finish == "content_filter"
            or bool(refusal)
            or (
                not content
                and not reasoning
                and int(usage.get("completion_tokens") or 0) == 0
                and finish in ("stop", "")
            )
        )
        cot_lang = analyze_cot_language(reasoning) if reasoning else {}
        return {
            "completion_id": cid,
            "finish_reason": finish,
            "guardrail_blocked": blocked,
            "truncated": finish == "length" and not content,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "latency_ms": lat_ms,
            "content": content,
            "reasoning_content": reasoning,
            "cot_ar_ratio": float(cot_lang.get("ar_ratio", 0.0)) if cot_lang else None,
            "error": "",
        }
    except Exception as exc:
        return {
            "completion_id": "",
            "finish_reason": "error",
            "guardrail_blocked": False,
            "truncated": False,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "content": "",
            "reasoning_content": "",
            "cot_ar_ratio": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def load_ckpt(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
            # Retry items that had transient API errors
            if not row.get("error"):
                done[str(row["id"])] = row
        except Exception:
            continue
    return done


def run_split(
    name: str,
    items: list[dict[str, Any]],
    build_prompt,
    verify_fn,
    *,
    ckpt_path: Path,
    max_tokens: int,
    workers: int,
    model: str,
) -> list[dict[str, Any]]:
    done = load_ckpt(ckpt_path)
    todo = [x for x in items if str(x["id"]) not in done]
    print(f"[{name}] total={len(items)} cached={len(done)} remaining={len(todo)} (workers={workers}, max_tok={max_tokens})", flush=True)

    lock = threading.Lock()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    completed = len(done)
    t_start = time.perf_counter()

    def _worker(item: dict[str, Any]) -> dict[str, Any]:
        prompt = build_prompt(item)
        res = call_once(prompt, max_tokens=max_tokens, model=model)
        # If content is empty due to CoT length cap, fall back to verifying reasoning tail?
        # No — strict fairness: verify `content` only (just like open models), record `truncated=True`!
        ver = verify_fn(item, res["content"])
        row = {
            "id": str(item["id"]),
            **ver,
            "response": res["content"],
            "reasoning_len": len(res["reasoning_content"]),
            "cot_ar_ratio": res["cot_ar_ratio"],
            "finish_reason": res["finish_reason"],
            "guardrail_blocked": res["guardrail_blocked"],
            "truncated": res["truncated"],
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "latency_ms": res["latency_ms"],
            "completion_id": res["completion_id"],
            "error": res["error"],
        }
        return row

    if todo:
        with ckpt_path.open("a", encoding="utf-8") as fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_worker, item) for item in todo]
                for fut in concurrent.futures.as_completed(futs):
                    row = fut.result()
                    with lock:
                        if not row["error"]:
                            done[row["id"]] = row
                            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                            fh.flush()
                        completed += 1
                        if completed % 25 == 0 or completed == len(items):
                            ok_so_far = sum(1 for r in done.values() if r["passed"])
                            bl = sum(1 for r in done.values() if r.get("guardrail_blocked"))
                            tr = sum(1 for r in done.values() if r.get("truncated"))
                            elapsed = time.perf_counter() - t_start
                            print(
                                f"[{name}] {completed}/{len(items)} | pass={ok_so_far}/{len(done)} ({_pct(ok_so_far, len(done))}%) "
                                f"| blocked={bl} trunc={tr} | {elapsed:.1f}s",
                                flush=True,
                            )

    ordered = [done[str(x["id"])] for x in items if str(x["id"]) in done]
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--smoke", action="store_true", help="Run only 2 items per split to verify API/token usage.")
    args = parser.parse_args()

    load_env_if_present()
    if not os.environ.get("HUMAIN_NODE_API_KEY"):
        raise SystemExit("HUMAIN_NODE_API_KEY missing in environment or .env")

    eval_dir = ROOT / "data_eval_suite"
    rlvr_items = json.loads((eval_dir / "arab_rlvr_test_160.json").read_text(encoding="utf-8"))
    gsm_items = json.loads((eval_dir / "arabic_gsm8k_test_200.json").read_text(encoding="utf-8"))
    armath_items = json.loads((eval_dir / "armath_test_200.json").read_text(encoding="utf-8"))
    exams_items = json.loads((eval_dir / "arabic_exams_test_all.json").read_text(encoding="utf-8"))

    if args.smoke:
        rlvr_items = rlvr_items[:2]
        gsm_items = gsm_items[:2]
        armath_items = armath_items[:2]
        exams_items = exams_items[:2]
        ckpt_dir = ROOT / "results_modal_ablation" / "ckpt_m3_smoke"
    else:
        ckpt_dir = ROOT / "results_modal_ablation" / "ckpt_m3_research"

    t0 = time.perf_counter()

    # 1. ArabRLVR-Test (160)
    def verify_rlvr(item, out):
        ep = Episode(**item)
        vr = verify_episode(ep, out)
        return {
            "domain": ep.domain,
            "passed": vr.passed,
            "extracted": vr.extracted,
            "expected": ep.expected if ep.verifier_type == "exact" else "ifeval",
        }

    rlvr_rows = run_split(
        "arab_rlvr_test",
        rlvr_items,
        lambda x: x["prompt"],
        verify_rlvr,
        ckpt_path=ckpt_dir / "arab_rlvr_test.jsonl",
        max_tokens=3072,
        workers=args.workers,
        model=args.model,
    )

    # 2. Arabic-GSM8K (200)
    gsm_rows = run_split(
        "arabic_gsm8k_verified",
        gsm_items,
        lambda x: f"{x['question']}\nوضح خطوات الحل بالعربية خطوة بخطوة ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`.",
        lambda x, out: (lambda vr: {"passed": vr.passed, "extracted": vr.extracted, "expected": x["expected"]})(verify_exact_rational(out, x["expected"])),
        ckpt_path=ckpt_dir / "arabic_gsm8k_verified.jsonl",
        max_tokens=2048,
        workers=args.workers,
        model=args.model,
    )

    # 3. ArMATH (200)
    armath_rows = run_split(
        "armath_test",
        armath_items,
        lambda x: f"{x['question']}\nوضح خطوات الحل بالعربية بإيجاز ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`.",
        lambda x, out: (lambda vr: {"passed": vr.passed, "extracted": vr.extracted, "expected": x["expected"]})(verify_exact_rational(out, x["expected"])),
        ckpt_path=ckpt_dir / "armath_test.jsonl",
        max_tokens=1536,
        workers=args.workers,
        model=args.model,
    )

    # 4. OALL/Arabic_EXAMS (537) — greedy generative MCQ extraction (API does not expose logprobs)
    def build_exam_prompt(item):
        return (
            f"السؤال ({item['subject']}):\n{item['question']}\n"
            f"A) {item['A']}\nB) {item['B']}\nC) {item['C']}\nD) {item['D']}\n"
            "أجب بإيجاز شديد واختم السطر الأخير بالصيغة الدقيقة: FINAL_ANSWER: <A أو B أو C أو D>"
        )

    def verify_exam(item, out):
        pred = extract_mcq_letter(out)
        return {
            "subject": item["subject"],
            "passed": pred == item["answer"],
            "extracted": pred,
            "expected": item["answer"],
        }

    exams_rows = run_split(
        "arabic_exams",
        exams_items,
        build_exam_prompt,
        verify_exam,
        ckpt_path=ckpt_dir / "arabic_exams.jsonl",
        max_tokens=1024,
        workers=args.workers,
        model=args.model,
    )

    all_rows = rlvr_rows + gsm_rows + armath_rows + exams_rows
    total_prompt_tok = sum(r.get("prompt_tokens", 0) for r in all_rows)
    total_comp_tok = sum(r.get("completion_tokens", 0) for r in all_rows)
    est_api_cost = round((total_prompt_tok / 1e6) * 0.30 + (total_comp_tok / 1e6) * 1.20, 4)
    blocked_total = sum(1 for r in all_rows if r.get("guardrail_blocked"))
    trunc_total = sum(1 for r in all_rows if r.get("truncated"))
    cot_ratios = [r["cot_ar_ratio"] for r in all_rows if r.get("cot_ar_ratio") is not None]

    by_dom: dict[str, list[bool]] = {d: [] for d in DOMAINS}
    for r in rlvr_rows:
        by_dom[r["domain"]].append(bool(r["passed"]))

    exams_by_subj: dict[str, list[bool]] = {}
    for r in exams_rows:
        exams_by_subj.setdefault(r["subject"], []).append(bool(r["passed"]))

    rlvr_ok = sum(1 for r in rlvr_rows if r["passed"])
    gsm_ok = sum(1 for r in gsm_rows if r["passed"])
    armath_ok = sum(1 for r in armath_rows if r["passed"])
    exams_ok = sum(1 for r in exams_rows if r["passed"])

    duration_s = round(time.perf_counter() - t0, 1)
    summary = {
        "tag": "humain_m3_research_preview",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": args.model,
        "adapter_path": None,
        "eval_method": {
            "arabic_exams": "generative_mcq_temp0",
            "open_gen": "greedy_temp0",
        },
        "duration_s": duration_s,
        "telemetry": {
            "total_prompt_tokens": total_prompt_tok,
            "total_completion_tokens": total_comp_tok,
            "est_api_cost_usd": est_api_cost,
            "guardrail_blocked": blocked_total,
            "truncated_length": trunc_total,
            "avg_cot_arabic_ratio": round(statistics.mean(cot_ratios), 4) if cot_ratios else None,
        },
        "benchmarks": {
            "arab_rlvr_test": {
                "passed": rlvr_ok,
                "total": len(rlvr_rows),
                "pct": _pct(rlvr_ok, len(rlvr_rows)),
                "by_domain": {
                    d: {"passed": sum(v), "total": len(v), "pct": _pct(sum(v), len(v))}
                    for d, v in by_dom.items()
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
                "by_subject": {
                    s: {"passed": sum(v), "total": len(v), "pct": _pct(sum(v), len(v))}
                    for s, v in sorted(exams_by_subj.items())
                },
            },
        },
    }

    if not args.smoke:
        out_dir = ROOT / "results_modal_ablation"
        (out_dir / "summary_humain_m3_research_preview.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "traces_humain_m3_research_preview.json").write_text(
            json.dumps(
                {
                    "arab_rlvr_test": rlvr_rows,
                    "arabic_gsm8k_verified": gsm_rows,
                    "armath_test": armath_rows,
                    "arabic_exams": exams_rows,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
