#!/usr/bin/env python3
"""Run ArabRLVR paired EN/AR verifiable reasoning benchmark live against HUMAIN Node."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as a script
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arab_rlvr.runner import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    TaskEvalResult,
    TurnTrace,
    evaluate_task_single_lang,
)
from arab_rlvr.tasks import TASKS, BilingualTask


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


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


def aggregate_summary(
    results: list[TaskEvalResult],
    *,
    model: str,
    base_url: str,
    max_tokens: int,
) -> dict[str, Any]:
    by_lang: dict[str, list[TaskEvalResult]] = {"en": [], "ar": []}
    for r in results:
        by_lang[r.lang].append(r)

    def summarize_group(items: list[TaskEvalResult]) -> dict[str, Any]:
        n = len(items)
        p1 = sum(1 for r in items if r.pass_at_1)
        p2 = sum(1 for r in items if r.pass_at_2)
        rec = sum(1 for r in items if r.recovered_by_rlvr)
        blocked = sum(1 for r in items if r.guardrail_blocked)
        trunc = sum(1 for r in items if r.truncated)
        t1_comp_toks = [r.turn1.completion_tokens for r in items if not r.guardrail_blocked and not r.turn1.error]
        t1_prompt_toks = [r.turn1.prompt_tokens for r in items if not r.guardrail_blocked and not r.turn1.error]
        t1_lat = [r.turn1.latency_ms for r in items if not r.guardrail_blocked and not r.turn1.error]
        cot_ar_ratios = [
            float(r.turn1.cot_lang.get("ar_ratio", 0.0))
            for r in items
            if r.turn1.reasoning_content.strip()
        ]
        dom_counts: dict[str, int] = {}
        for r in items:
            if r.turn1.reasoning_content.strip():
                dom = str(r.turn1.cot_lang.get("dominant_lang", "none"))
                dom_counts[dom] = dom_counts.get(dom, 0) + 1
        return {
            "total": n,
            "pass_at_1": p1,
            "pass_at_1_pct": _pct(p1, n),
            "pass_at_2": p2,
            "pass_at_2_pct": _pct(p2, n),
            "rlvr_recovered": rec,
            "rlvr_lift_pp": round(_pct(p2, n) - _pct(p1, n), 1),
            "guardrail_blocked": blocked,
            "truncated_length": trunc,
            "avg_prompt_tokens_t1": round(statistics.mean(t1_prompt_toks), 1) if t1_prompt_toks else 0.0,
            "avg_completion_tokens_t1": round(statistics.mean(t1_comp_toks), 1) if t1_comp_toks else 0.0,
            "avg_latency_ms_t1": round(statistics.mean(t1_lat), 1) if t1_lat else 0.0,
            "total_prompt_tokens_all_turns": sum(
                r.turn1.prompt_tokens + (r.turn2.prompt_tokens if r.turn2 else 0) for r in items
            ),
            "total_completion_tokens_all_turns": sum(
                r.turn1.completion_tokens + (r.turn2.completion_tokens if r.turn2 else 0) for r in items
            ),
            "cot_traces_present": len(cot_ar_ratios),
            "avg_cot_arabic_ratio": round(statistics.mean(cot_ar_ratios), 3) if cot_ar_ratios else 0.0,
            "cot_dominant_lang_counts": dom_counts,
        }

    overall_en = summarize_group(by_lang["en"])
    overall_ar = summarize_group(by_lang["ar"])

    domains = sorted({r.domain for r in results})
    by_domain: dict[str, Any] = {}
    for d in domains:
        d_en = [r for r in by_lang["en"] if r.domain == d]
        d_ar = [r for r in by_lang["ar"] if r.domain == d]
        s_en = summarize_group(d_en)
        s_ar = summarize_group(d_ar)
        by_domain[d] = {
            "en": s_en,
            "ar": s_ar,
            "cross_lingual_tax_p1_pp": round(s_en["pass_at_1_pct"] - s_ar["pass_at_1_pct"], 1),
            "cross_lingual_tax_p2_pp": round(s_en["pass_at_2_pct"] - s_ar["pass_at_2_pct"], 1),
        }

    # Paired task-level concordance (EN vs AR on identical problems)
    en_map = {r.task_id: r for r in by_lang["en"]}
    ar_map = {r.task_id: r for r in by_lang["ar"]}
    paired_rows = []
    en_only_p1 = 0
    ar_only_p1 = 0
    both_pass_p1 = 0
    both_fail_p1 = 0
    for t in TASKS:
        re_ = en_map.get(t.id)
        ra_ = ar_map.get(t.id)
        if not re_ or not ra_:
            continue
        if re_.pass_at_1 and ra_.pass_at_1:
            both_pass_p1 += 1
        elif re_.pass_at_1 and not ra_.pass_at_1:
            en_only_p1 += 1
        elif not re_.pass_at_1 and ra_.pass_at_1:
            ar_only_p1 += 1
        else:
            both_fail_p1 += 1
        paired_rows.append(
            {
                "task_id": t.id,
                "domain": t.domain,
                "verifier_type": t.verifier_type,
                "expected": t.expected,
                "en_p1": re_.pass_at_1,
                "en_p2": re_.pass_at_2,
                "en_extracted_t1": re_.turn1.extracted,
                "en_extracted_t2": re_.turn2.extracted if re_.turn2 else "",
                "en_tokens_t1": re_.turn1.completion_tokens,
                "en_latency_ms_t1": re_.turn1.latency_ms,
                "en_finish_t1": re_.turn1.finish_reason,
                "en_cot_ar_ratio": re_.turn1.cot_lang.get("ar_ratio", 0.0),
                "ar_p1": ra_.pass_at_1,
                "ar_p2": ra_.pass_at_2,
                "ar_extracted_t1": ra_.turn1.extracted,
                "ar_extracted_t2": ra_.turn2.extracted if ra_.turn2 else "",
                "ar_tokens_t1": ra_.turn1.completion_tokens,
                "ar_latency_ms_t1": ra_.turn1.latency_ms,
                "ar_finish_t1": ra_.turn1.finish_reason,
                "ar_cot_ar_ratio": ra_.turn1.cot_lang.get("ar_ratio", 0.0),
                "ar_cot_dom": ra_.turn1.cot_lang.get("dominant_lang", "none"),
                "ar_recovered_rlvr": ra_.recovered_by_rlvr,
                "en_recovered_rlvr": re_.recovered_by_rlvr,
            }
        )

    tot_in = overall_en["total_prompt_tokens_all_turns"] + overall_ar["total_prompt_tokens_all_turns"]
    tot_out = overall_en["total_completion_tokens_all_turns"] + overall_ar["total_completion_tokens_all_turns"]
    est_cost_usd = round((tot_in * 0.30 + tot_out * 1.20) / 1_000_000.0, 4)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "base_url": base_url,
        "max_tokens": max_tokens,
        "task_count_paired": len(paired_rows),
        "overall": {
            "en": overall_en,
            "ar": overall_ar,
            "cross_lingual_tax_p1_pp": round(overall_en["pass_at_1_pct"] - overall_ar["pass_at_1_pct"], 1),
            "cross_lingual_tax_p2_pp": round(overall_en["pass_at_2_pct"] - overall_ar["pass_at_2_pct"], 1),
            "completion_token_overhead_ar_vs_en_pct": (
                round(
                    100.0
                    * (overall_ar["avg_completion_tokens_t1"] - overall_en["avg_completion_tokens_t1"])
                    / overall_en["avg_completion_tokens_t1"],
                    1,
                )
                if overall_en["avg_completion_tokens_t1"]
                else 0.0
            ),
            "latency_overhead_ar_vs_en_pct": (
                round(
                    100.0
                    * (overall_ar["avg_latency_ms_t1"] - overall_en["avg_latency_ms_t1"])
                    / overall_en["avg_latency_ms_t1"],
                    1,
                )
                if overall_en["avg_latency_ms_t1"]
                else 0.0
            ),
            "paired_concordance_p1": {
                "both_pass": both_pass_p1,
                "en_pass_ar_fail": en_only_p1,
                "ar_pass_en_fail": ar_only_p1,
                "both_fail": both_fail_p1,
            },
            "estimated_total_cost_usd": est_cost_usd,
        },
        "by_domain": by_domain,
        "paired_tasks": paired_rows,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    ov = summary["overall"]
    en = ov["en"]
    ar = ov["ar"]
    conc = ov["paired_concordance_p1"]

    lines: list[str] = [
        "# ArabRLVR — Live Bilingual Verifiable Reasoning & Lean 4 Report",
        "",
        f"- **Model:** `{summary['model']}` (`{summary['base_url']}`)",
        f"- **Run timestamp (UTC):** `{summary['generated_at_utc']}`",
        f"- **Design:** {summary['task_count_paired']} mathematically identical paired **English vs. Arabic** tasks (22 exact zero-float rational / Z3 SMT / Sovereign Saudi ground truths + 4 real **Lean 4.36.0** kernel-verified proofs), temperature `0.0`, `max_tokens={summary['max_tokens']}`.",
        f"- **Estimated API spend:** `~${ov['estimated_total_cost_usd']:.4f}`",
        "",
        "## 1. Headline Results (EN vs. AR + RLVR Verifier-Guided Pass@2)",
        "",
        "| Metric | English (EN) | Arabic (AR) | Delta (AR vs EN) |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Pass@1 (Zero-shot)** | **{en['pass_at_1']}/{en['total']} ({en['pass_at_1_pct']}%)** | **{ar['pass_at_1']}/{ar['total']} ({ar['pass_at_1_pct']}%)** | **{-ov['cross_lingual_tax_p1_pp']:+.1f} pp** |",
        f"| **Pass@2 (RLVR Verifier Feedback)** | **{en['pass_at_2']}/{en['total']} ({en['pass_at_2_pct']}%)** | **{ar['pass_at_2']}/{ar['total']} ({ar['pass_at_2_pct']}%)** | **{-ov['cross_lingual_tax_p2_pp']:+.1f} pp** |",
        f"| **RLVR Self-Correction Lift** | +{en['rlvr_recovered']} tasks (+{en['rlvr_lift_pp']:.1f} pp) | +{ar['rlvr_recovered']} tasks (+{ar['rlvr_lift_pp']:.1f} pp) | — |",
        f"| **Avg Completion Tokens (Turn 1)** | {en['avg_completion_tokens_t1']} | {ar['avg_completion_tokens_t1']} | {ov['completion_token_overhead_ar_vs_en_pct']:+.1f}% |",
        f"| **Avg Latency (Turn 1, ms)** | {en['avg_latency_ms_t1']} | {ar['avg_latency_ms_t1']} | {ov['latency_overhead_ar_vs_en_pct']:+.1f}% |",
        f"| **Avg Arabic Share in `reasoning_content`** | {round(en['avg_cot_arabic_ratio']*100, 1)}% | {round(ar['avg_cot_arabic_ratio']*100, 1)}% | — |",
        f"| **`reasoning_content` Dominant Language** | `{en['cot_dominant_lang_counts']}` | `{ar['cot_dominant_lang_counts']}` | — |",
        f"| **Guardrail Blocked (`content_filter`)** | {en['guardrail_blocked']} | {ar['guardrail_blocked']} | — |",
        f"| **Length Truncated (`finish_reason=length`)** | {en['truncated_length']} | {ar['truncated_length']} | — |",
        "",
        "### Paired Task Concordance at Pass@1",
        f"- **Both EN & AR passed:** `{conc['both_pass']}/{summary['task_count_paired']}`",
        f"- **EN passed, AR failed (Cross-Lingual Tax):** `{conc['en_pass_ar_fail']}/{summary['task_count_paired']}`",
        f"- **AR passed, EN failed:** `{conc['ar_pass_en_fail']}/{summary['task_count_paired']}`",
        f"- **Both EN & AR failed:** `{conc['both_fail']}/{summary['task_count_paired']}`",
        "",
        "## 2. Breakdown by Domain",
        "",
        "| Domain | EN Pass@1 | AR Pass@1 | EN Pass@2 | AR Pass@2 | Tax @ P1 (EN − AR) | AR CoT Arabic % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for dom, d in summary["by_domain"].items():
        de, da = d["en"], d["ar"]
        lines.append(
            f"| `{dom}` | {de['pass_at_1']}/{de['total']} ({de['pass_at_1_pct']}%) | "
            f"{da['pass_at_1']}/{da['total']} ({da['pass_at_1_pct']}%) | "
            f"{de['pass_at_2']}/{de['total']} ({de['pass_at_2_pct']}%) | "
            f"{da['pass_at_2']}/{da['total']} ({da['pass_at_2_pct']}%) | "
            f"{d['cross_lingual_tax_p1_pp']:+.1f} pp | "
            f"{round(da['avg_cot_arabic_ratio']*100, 1)}% |"
        )

    lines.extend(
        [
            "",
            f"## 3. Full Paired Task Matrix ({summary['task_count_paired']} Tasks × 2 Languages)",
            "",
            "| Task ID | Domain | EN P1 → P2 | AR P1 → P2 | EN T1 Toks | AR T1 Toks | AR CoT Dom (Ar%) | Notes |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )

    for row in summary["paired_tasks"]:
        en_s = f"{'PASS' if row['en_p1'] else 'FAIL'} → {'PASS' if row['en_p2'] else 'FAIL'}"
        ar_s = f"{'PASS' if row['ar_p1'] else 'FAIL'} → {'PASS' if row['ar_p2'] else 'FAIL'}"
        notes = []
        if row["en_p1"] and not row["ar_p1"]:
            notes.append("EN✓/AR✗ tax")
        if row["ar_p1"] and not row["en_p1"]:
            notes.append("AR✓/EN✗")
        if row["ar_recovered_rlvr"]:
            notes.append("AR RLVR-fixed")
        if row["en_recovered_rlvr"]:
            notes.append("EN RLVR-fixed")
        if row["en_finish_t1"] == "length":
            notes.append("EN-trunc")
        if row["ar_finish_t1"] == "length":
            notes.append("AR-trunc")
        if not row["ar_p1"] and row["ar_extracted_t1"]:
            notes.append(f"AR1={row['ar_extracted_t1']}")
        if not row["en_p1"] and row["en_extracted_t1"]:
            notes.append(f"EN1={row['en_extracted_t1']}")
        lines.append(
            f"| `{row['task_id']}` | `{row['domain']}` | {en_s} | {ar_s} | "
            f"{row['en_tokens_t1']} | {row['ar_tokens_t1']} | "
            f"{row['ar_cot_dom']} ({round(float(row['ar_cot_ar_ratio'])*100, 1)}%) | "
            f"{', '.join(notes) if notes else 'clean pass'} |"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    load_env_if_present()
    parser = argparse.ArgumentParser(description="Run ArabRLVR paired EN/AR live evaluation.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=4, help="Parallel API workers.")
    parser.add_argument("--out", default="./results_live")
    parser.add_argument("--no-retry", action="store_true", help="Disable RLVR Pass@2 retry.")
    parser.add_argument("--only", default="", help="Comma-separated subset of task IDs to run.")
    parser.add_argument("--skip-lean", action="store_true", help="Skip lean4 tasks for now.")
    parser.add_argument("--resume", action="store_true", help="Reuse cached valid traces in out/traces/.")
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    selected_tasks: list[BilingualTask] = TASKS
    if args.only.strip():
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        selected_tasks = [t for t in TASKS if t.id in wanted]
    if args.skip_lean:
        selected_tasks = [t for t in selected_tasks if t.verifier_type != "lean4"]

    jobs: list[tuple[BilingualTask, str]] = []
    cached_results: list[TaskEvalResult] = []
    for t in selected_tasks:
        for lang in ("en", "ar"):
            trace_path = traces_dir / f"{t.id}__{lang}.json"
            if args.resume and trace_path.exists():
                raw = json.loads(trace_path.read_text(encoding="utf-8"))
                t1_d = raw["turn1"]
                t2_d = raw.get("turn2")
                if not t1_d.get("error"):
                    cached_results.append(
                        TaskEvalResult(
                            task_id=raw["task_id"],
                            domain=raw["domain"],
                            verifier_type=raw["verifier_type"],
                            lang=raw["lang"],
                            pass_at_1=raw["pass_at_1"],
                            pass_at_2=raw["pass_at_2"],
                            recovered_by_rlvr=raw["recovered_by_rlvr"],
                            guardrail_blocked=raw["guardrail_blocked"],
                            truncated=raw["truncated"],
                            turn1=TurnTrace(**t1_d),
                            turn2=TurnTrace(**t2_d) if t2_d else None,
                        )
                    )
                    continue
            jobs.append((t, lang))

    print(
        f"[ArabRLVR] Starting live paired eval: {len(selected_tasks)} tasks × 2 langs "
        f"(cached={len(cached_results)}, to_run={len(jobs)}) on {args.model} "
        f"(workers={args.workers}, max_tokens={args.max_tokens})",
        flush=True,
    )

    results: list[TaskEvalResult] = list(cached_results)

    def _run_job(job: tuple[BilingualTask, str]) -> TaskEvalResult:
        task, lang = job
        return evaluate_task_single_lang(
            task,
            lang=lang,
            model=args.model,
            base_url=args.base_url,
            max_tokens=args.max_tokens,
            enable_rlvr_retry=not args.no_retry,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        fut_map = {ex.submit(_run_job, job): job for job in jobs}
        done_count = 0
        for fut in concurrent.futures.as_completed(fut_map):
            task, lang = fut_map[fut]
            res = fut.result()
            results.append(res)
            done_count += 1
            trace_path = traces_dir / f"{task.id}__{lang}.json"
            trace_path.write_text(json.dumps(res.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            p1_str = "PASS" if res.pass_at_1 else "FAIL"
            p2_str = "PASS" if res.pass_at_2 else "FAIL"
            extra = f" RLVR_RECOVERED" if res.recovered_by_rlvr else ""
            if res.guardrail_blocked:
                extra += " GUARDRAIL_BLOCKED"
            if res.truncated:
                extra += " TRUNCATED"
            print(
                f"[{done_count:02d}/{len(jobs):02d}] {task.id:34s} [{lang.upper()}] "
                f"P1={p1_str} P2={p2_str} tok={res.turn1.completion_tokens:4d} "
                f"lat={res.turn1.latency_ms:5d}ms cot_ar={res.turn1.cot_lang.get('ar_ratio', 0.0):.2f}{extra}",
                flush=True,
            )

    summary = aggregate_summary(
        results,
        model=args.model,
        base_url=args.base_url,
        max_tokens=args.max_tokens,
    )
    summary_path = out_dir / "arab_rlvr_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_md = render_markdown_report(summary)
    report_path = ROOT / "ARAB_RLVR_REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")
    (out_dir / "ARAB_RLVR_REPORT.md").write_text(report_md, encoding="utf-8")

    print("\n" + "=" * 72, flush=True)
    ov = summary["overall"]
    print(
        f"EN Pass@1: {ov['en']['pass_at_1']}/{ov['en']['total']} ({ov['en']['pass_at_1_pct']}%) "
        f"-> Pass@2: {ov['en']['pass_at_2']}/{ov['en']['total']} ({ov['en']['pass_at_2_pct']}%)",
        flush=True,
    )
    print(
        f"AR Pass@1: {ov['ar']['pass_at_1']}/{ov['ar']['total']} ({ov['ar']['pass_at_1_pct']}%) "
        f"-> Pass@2: {ov['ar']['pass_at_2']}/{ov['ar']['total']} ({ov['ar']['pass_at_2_pct']}%)",
        flush=True,
    )
    print(f"Summary JSON: {summary_path}", flush=True)
    print(f"Report MD:    {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
