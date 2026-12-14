#!/usr/bin/env python3
"""Test RLVR compiler-in-the-loop intervention on Lean 4.36.0 tasks (AR) against humain-m3-preview.

Hypothesis: Baseline M3 scores 0/4 (0%) on core Lean 4.36.0 proofs because it burns all 8,192 tokens
mentally simulating Lean tactics inside `reasoning_content`. Pairing M3 with concise draft discipline
and a 3-turn real Lean 4.36.0 kernel compiler loop recovers formal proof synthesis dramatically.
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.run_arab_rlvr import load_env_if_present
from arab_rlvr.runner import DEFAULT_BASE_URL, DEFAULT_MODEL, call_humain_chat
from arab_rlvr.tasks import TASKS, BilingualTask
from arab_rlvr.verifiers import verify_lean4_proof

SYSTEM_LEAN_RLVR_AR = (
    "أنت مهندس تحقق صوري بلغة Lean 4 (النواة الأساسية فقط بدون Mathlib). "
    "قاعدة حاسمة: لا تُطل التفكير الداخلي أبداً (أقل من ٣٠٠ كلمة تفكير) — اكتب فوراً كتلة ```lean قصيرة وقابلة للتجميع "
    "باستخدام تكتيكات النواة البسيطة مثل `induction` و `cases` و `simp` و `omega` و `decide` و `Nat.mul_add` و `Nat.add_mul` و `Nat.div_le_div_right`. "
    "سيقوم مُترجم Lean 4.36.0 الفعلي بفحص برهانك فوراً وإرجاع أي خطأ دقيق لتصحيحه."
)


def run_lean_rlvr_task(task: BilingualTask, max_turns: int = 3) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_LEAN_RLVR_AR},
        {"role": "user", "content": task.prompt_ar},
    ]
    turns = []
    passed = False
    for turn_idx in range(1, max_turns + 1):
        resp = call_humain_chat(
            messages=messages,
            model=DEFAULT_MODEL,
            base_url=DEFAULT_BASE_URL,
            max_tokens=4096,
            temperature=0.0,
        )
        if not resp["ok"]:
            turns.append({"turn": turn_idx, "error": resp["error"], "passed": False})
            break
        data = resp["data"]
        c0 = (data.get("choices") or [{}])[0]
        msg = c0.get("message") or {}
        content = str(msg.get("content") or "")
        finish = str(c0.get("finish_reason") or "")
        usage = data.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or 0)
        vres = verify_lean4_proof(content, header_code=task.lean_header, required_signature=task.expected)
        turns.append(
            {
                "turn": turn_idx,
                "completion_id": data.get("id", ""),
                "finish_reason": finish,
                "completion_tokens": comp_toks,
                "latency_ms": resp["latency_ms"],
                "passed": vres.passed,
                "extracted": vres.extracted,
                "feedback": vres.feedback,
                "content": content,
            }
        )
        if vres.passed:
            passed = True
            break
        if turn_idx < max_turns:
            messages.append({"role": "assistant", "content": content or "(truncated before code)"})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"نتيجة مترجم Lean 4.36.0:\n{vres.feedback}\n\n"
                        "فكّر بإيجاز شديد (أقل من ٢٠٠ كلمة) وأعد كتابة كتلة ```lean كاملة ومُصححة فقط."
                    ),
                }
            )
    return {
        "task_id": task.id,
        "lang": "ar",
        "passed": passed,
        "solved_on_turn": next((t["turn"] for t in turns if t.get("passed")), None),
        "turns": turns,
    }


def main() -> int:
    load_env_if_present()
    lean_tasks = [t for t in TASKS if t.verifier_type == "lean4"]
    print(f"[ArabRLVR-LeanLoop] Running {len(lean_tasks)} Lean 4.36.0 AR tasks (up to 3 compiler-guided turns)...", flush=True)
    out = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_lean_rlvr_task, t, 3): t for t in lean_tasks}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            out.append(res)
            toks = [t.get("completion_tokens", 0) for t in res["turns"]]
            print(
                f"  {res['task_id']:34s} passed={res['passed']} solved_on_turn={res['solved_on_turn']} toks={toks}",
                flush=True,
            )
    out.sort(key=lambda r: r["task_id"])
    p = Path(ROOT / "results_live" / "lean_rlvr_loop_ar.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    solved = sum(1 for r in out if r["passed"])
    print(f"\n[ArabRLVR-LeanLoop] AR Lean 4.36.0 Compiler-Loop Pass@3: {solved}/{len(out)} ({round(100*solved/len(out), 1)}%)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
