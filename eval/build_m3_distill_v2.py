#!/usr/bin/env python3
"""Build strictly verifier-checked (reward == 1.0), Goldilocks-length native-Arabic CoT training corpus
by distilling HUMAIN's own `humain-m3-research-preview` (428B MoE) onto:
  1. 1,500 strictly train-only `IFM/Arabic-gsm8k_verified:main_train` questions (replacing terse 245-char human shortcuts
     that caused 65% CoT compression with clear, verified step-by-step Arabic solutions).
  2. 400 fresh hard `ArabRLVR-Gym` train episodes (seeds 450,000..450,399, strictly < 800,000 vs test >= 900,000),
     heavily weighting the hardest reasoning domains (number_theory, combinatorics, z3, saudi_labor_mirath_zakat, abjad, ifeval).

Enforces hard programmatic 0% overlap checks against all 1,097 test items in `data_eval_suite/`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arab_rlvr.gym import Episode, generate_episode, verify_episode
from arab_rlvr.runner import DEFAULT_BASE_URL, call_humain_chat
from arab_rlvr.verifiers import verify_exact_rational

MODEL_ID = "humain-m3-research-preview"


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


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _ar_ratio(text: str) -> float:
    ar = len(re.findall(r"[\u0600-\u06FF]", text))
    en = len(re.findall(r"[A-Za-z]", text))
    return ar / (ar + en) if (ar + en) else 0.0


def load_forbidden_test_prompts() -> set[str]:
    eval_dir = ROOT / "data_eval_suite"
    forb: set[str] = set()
    for fn in ("arab_rlvr_test_160.json", "arabic_gsm8k_test_200.json", "armath_test_200.json", "arabic_exams_test_all.json"):
        items = json.loads((eval_dir / fn).read_text(encoding="utf-8"))
        for it in items:
            for k in ("prompt", "question"):
                if it.get(k):
                    forb.add(_norm(it[k]))
    return forb


def load_gsm_train_candidates(forbidden: set[str], limit: int) -> list[dict[str, Any]]:
    t1_prompts = {
        _norm(json.loads(ln)["messages"][0]["content"])
        for ln in (ROOT / "data_rlvr_train" / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    v2_rows = [
        json.loads(ln)["messages"]
        for ln in (ROOT / "data_rlvr_train" / "train_v2_mixed.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for idx, msgs in enumerate(v2_rows):
        u = msgs[0]["content"]
        a = msgs[1]["content"]
        nu = _norm(u)
        if nu in t1_prompts or nu in seen:
            continue
        # Extract raw question line(s) before instruction suffix to check against forbidden test questions
        q_core = _norm(u.split("\nوضح خطوات الحل")[0])
        if q_core in forbidden or nu in forbidden:
            continue
        m = re.search(r"FINAL_ANSWER\s*:\s*([^\n]+)", a)
        if not m:
            continue
        expected = m.group(1).strip()
        seen.add(nu)
        out.append({"id": f"GSM_TR_{idx:04d}", "user_prompt": u, "question_core": q_core, "expected": expected})
        if len(out) >= limit:
            break
    return out


def build_hard_gym_episodes(forbidden: set[str]) -> list[Episode]:
    # Weight hardest domains heavily while covering all 8 procedural domains at unseen train seeds 450,000..450,999
    plan = [
        ("saudi_labor_mirath_zakat", 80),
        ("number_theory_mod", 70),
        ("combinatorics_prob", 70),
        ("z3_optimization", 70),
        ("arabic_orthography_abjad", 60),
        ("saudi_zatca_finance", 40),
        ("qudrat_multi_step", 40),
        ("arabic_ifeval_constraints", 40),
    ]
    eps: list[Episode] = []
    seed = 450_000
    for dom, count in plan:
        added = 0
        while added < count:
            ep = generate_episode(dom, seed)
            seed += 1
            if _norm(ep.prompt) in forbidden:
                continue
            eps.append(ep)
            added += 1
    return eps


def load_ckpt(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            r = json.loads(ln)
            if not r.get("error"):
                done[str(r["id"])] = r
        except Exception:
            continue
    return done


def distill_batch(
    name: str,
    tasks: list[dict[str, Any]],
    *,
    ckpt_path: Path,
    workers: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    done = load_ckpt(ckpt_path)
    todo = [t for t in tasks if str(t["id"]) not in done]
    print(f"[{name}] total={len(tasks)} cached={len(done)} remaining={len(todo)} (workers={workers})", flush=True)

    lock = threading.Lock()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    completed = len(done)
    t0 = time.perf_counter()

    def _run_one(task: dict[str, Any]) -> dict[str, Any]:
        sys_msg = (
            "أنت معلم رياضيات ومنطق خبير باللغة العربية الفصحى. "
            "اشرح الحل بالعربية الواضحة خطوة بخطوة في 4 إلى 8 أسطر مرتبة ومنظمة دون إطالة زائدة (يفضل أقل من 950 حرفاً)، "
            "وتحقق من كل عملية حسابية بدقة، ثم اختم بالصيغة المطلوبة تماماً."
        )
        # For IFEval constraint tasks, do NOT add conflicting formatting instructions
        if task.get("kind") == "ifeval":
            msgs = [{"role": "user", "content": task["teacher_prompt"]}]
        else:
            msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": task["teacher_prompt"]},
            ]
        wrap = call_humain_chat(
            messages=msgs,
            model=MODEL_ID,
            base_url=DEFAULT_BASE_URL,
            max_tokens=max_tokens,
            temperature=0.0,
            timeout_s=150.0,
            max_retries=4,
        )
        if not wrap.get("ok"):
            return {"id": task["id"], "passed": False, "error": str(wrap.get("error") or "api_err")}
        data = wrap.get("data") or {}
        choice = (data.get("choices") or [{}])[0]
        content = ((choice.get("message") or {}).get("content") or "").strip()
        usage = data.get("usage") or {}

        if task["kind"] == "gsm":
            vr = verify_exact_rational(content, task["expected"])
            passed = bool(vr.passed)
        else:
            ep = Episode(**task["episode"])
            vr = verify_episode(ep, content)
            passed = bool(vr.passed)

        return {
            "id": task["id"],
            "kind": task["kind"],
            "domain": task.get("domain", "arabic_gsm8k_train"),
            "user_prompt": task["user_prompt"],
            "assistant": content,
            "passed": passed,
            "char_len": len(content),
            "ar_ratio": round(_ar_ratio(content), 3),
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "error": "",
        }

    if todo:
        with ckpt_path.open("a", encoding="utf-8") as fh:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_run_one, t) for t in todo]
                for fut in concurrent.futures.as_completed(futs):
                    row = fut.result()
                    with lock:
                        if not row.get("error"):
                            done[str(row["id"])] = row
                            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                            fh.flush()
                        completed += 1
                        if completed % 50 == 0 or completed == len(tasks):
                            ok = sum(1 for r in done.values() if r.get("passed"))
                            print(
                                f"[{name}] {completed}/{len(tasks)} | verified={ok}/{len(done)} "
                                f"({100.0*ok/max(1,len(done)):.1f}%) | {time.perf_counter()-t0:.1f}s",
                                flush=True,
                            )

    return [done[str(t["id"])] for t in tasks if str(t["id"]) in done]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gsm-limit", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    load_env_if_present()
    if not os.environ.get("HUMAIN_NODE_API_KEY"):
        raise SystemExit("HUMAIN_NODE_API_KEY missing")

    forbidden = load_forbidden_test_prompts()
    print(f"Loaded {len(forbidden)} forbidden zero-leakage test prompt keys.", flush=True)

    gsm_cands = load_gsm_train_candidates(forbidden, limit=args.gsm_limit)
    gym_eps = build_hard_gym_episodes(forbidden)

    ckpt_dir = ROOT / "data_rlvr_train" / "ckpt_m3_distill_v2"
    gsm_tasks = [
        {
            "id": x["id"],
            "kind": "gsm",
            "domain": "arabic_gsm8k_train",
            "user_prompt": x["user_prompt"],
            "teacher_prompt": x["user_prompt"],
            "expected": x["expected"],
        }
        for x in gsm_cands
    ]
    gym_tasks = [
        {
            "id": ep.id,
            "kind": "ifeval" if ep.verifier_type == "ifeval" else "gym",
            "domain": ep.domain,
            "user_prompt": ep.prompt,
            "teacher_prompt": ep.prompt,
            "episode": ep.__dict__,
        }
        for ep in gym_eps
    ]

    t0 = time.perf_counter()
    gsm_res = distill_batch("gsm8k_m3_teacher", gsm_tasks, ckpt_path=ckpt_dir / "gsm.jsonl", workers=args.workers, max_tokens=1536)
    gym_res = distill_batch("gym_hard_m3_teacher", gym_tasks, ckpt_path=ckpt_dir / "gym.jsonl", workers=args.workers, max_tokens=2048)

    # Filter strictly verified Goldilocks full-CoT native-Arabic solutions
    kept_gsm: list[dict[str, Any]] = []
    for r in gsm_res:
        if not r.get("passed"):
            continue
        ans = r["assistant"]
        if not (140 <= len(ans) <= 1800):
            continue
        if r.get("ar_ratio", 0.0) < 0.55:
            continue
        if "FINAL_ANSWER:" not in ans:
            continue
        kept_gsm.append({"messages": [{"role": "user", "content": r["user_prompt"]}, {"role": "assistant", "content": ans}]})

    kept_gym: list[dict[str, Any]] = []
    for r in gym_res:
        if not r.get("passed"):
            continue
        ans = r["assistant"]
        if not (60 <= len(ans) <= 2200):
            continue
        if r.get("domain") != "arabic_ifeval_constraints" and r.get("ar_ratio", 0.0) < 0.50:
            continue
        kept_gym.append({"messages": [{"role": "user", "content": r["user_prompt"]}, {"role": "assistant", "content": ans}]})

    # Load existing verified ArabRLVR-1K train/valid
    base_train = [
        json.loads(ln)
        for ln in (ROOT / "data_rlvr_train" / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    base_valid = [
        json.loads(ln)
        for ln in (ROOT / "data_rlvr_train" / "valid.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    rng = random.Random(2026)
    rng.shuffle(kept_gsm)
    rng.shuffle(kept_gym)

    # Hold out 80 GSM + 30 Gym for validation
    val_v3 = base_valid + kept_gsm[:80] + kept_gym[:30]
    train_v3 = base_train + kept_gsm[80:] + kept_gym[30:]
    rng.shuffle(train_v3)

    # Final hard zero-leakage verification!
    for split_name, rows in (("train_v3", train_v3), ("valid_v3", val_v3)):
        for row in rows:
            u = _norm(row["messages"][0]["content"])
            u_core = _norm(row["messages"][0]["content"].split("\nوضح خطوات الحل")[0])
            assert u not in forbidden and u_core not in forbidden, f"LEAKAGE DETECTED in {split_name}!"

    out_train = ROOT / "data_rlvr_train" / "train_v3_m3distill.jsonl"
    out_valid = ROOT / "data_rlvr_train" / "valid_v3_m3distill.jsonl"
    out_train.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train_v3) + "\n", encoding="utf-8")
    out_valid.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in val_v3) + "\n", encoding="utf-8")

    tot_in = sum(r.get("prompt_tokens", 0) for r in gsm_res + gym_res)
    tot_out = sum(r.get("completion_tokens", 0) for r in gsm_res + gym_res)
    est_cost = round((tot_in / 1e6) * 0.30 + (tot_out / 1e6) * 1.20, 4)
    avg_gsm_len = round(sum(len(x["messages"][1]["content"]) for x in kept_gsm) / max(1, len(kept_gsm)), 1)
    avg_gym_len = round(sum(len(x["messages"][1]["content"]) for x in kept_gym) / max(1, len(kept_gym)), 1)

    stats = {
        "duration_s": round(time.perf_counter() - t0, 1),
        "est_api_cost_usd": est_cost,
        "kept_gsm_verified": len(kept_gsm),
        "kept_gym_verified": len(kept_gym),
        "base_arabrlvr_train": len(base_train),
        "train_v3_total": len(train_v3),
        "valid_v3_total": len(val_v3),
        "avg_gsm_m3_cot_chars": avg_gsm_len,
        "avg_gym_m3_cot_chars": avg_gym_len,
        "zero_leakage_verified": True,
    }
    print("\n=== M3 DISTILL V2 CORPUS BUILT ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
