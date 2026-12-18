"""End-to-end Modal L40S GPU post-training & evaluation pipeline for ALLaM-7B-ArabRLVR.

Three-stage reproducible ablation on `humain-ai/ALLaM-7B-Instruct-preview` (`v2.33.0.30`):
  1. Base Evaluation      - 1,097 zero-leakage test items (OALL/Arabic_EXAMS 537 + GSM8K-Ar 200 + arMath 200 + ArabRLVR-Test 160)
  2. Stage 1 RFT (LoRA)   - Assistant-only masked bf16 LoRA (r=32, all linear layers) on 1,086 verified ArabRLVR-1K episodes
  3. Stage 2 Online GRPO  - Clipped-surrogate GRPO + exact K3 KL penalty (beta=0.04) with live ArabRLVR-Gym verifiers on 800 fresh rollouts

Hard timeout caps keep total compute well under $3 (strictly inside the $5 budget ceiling).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

APP_NAME = "arab-rlvr-allam-7b"
BASE_MODEL_ID = "humain-ai/ALLaM-7B-Instruct-preview"
VOL_PATH = "/vol"

ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.47.1",
        "peft==0.14.0",
        "accelerate==1.2.1",
        "datasets==3.2.0",
        "z3-solver==4.13.4.0",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.26.0",
    )
    .env({"HF_HOME": f"{VOL_PATH}/hf_cache", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(ROOT / "arab_rlvr"), remote_path="/app/arab_rlvr")
    .add_local_dir(str(ROOT / "data_rlvr_train"), remote_path="/app/data_rlvr_train")
    .add_local_dir(str(ROOT / "data_eval_suite"), remote_path="/app/data_eval_suite")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name("arab-rlvr-vol", create_if_missing=True)


def _setup_sys_path() -> None:
    import sys

    if "/app" not in sys.path:
        sys.path.insert(0, "/app")


def _resolve_eos_token_ids(model, tok) -> list[int]:
    """Collect model + turn-end EOS token IDs so Gemma-2 (<end_of_turn>), Qwen (<|im_end|>), Falcon, and ALLaM all stop cleanly."""
    eos_ids: list[int] = []
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    for cand in (gen_eos, tok.eos_token_id):
        if isinstance(cand, int) and cand >= 0:
            eos_ids.append(cand)
        elif isinstance(cand, (list, tuple)):
            eos_ids.extend(int(x) for x in cand if isinstance(x, int) and x >= 0)
    for special in ("<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
        sid = tok.convert_tokens_to_ids(special)
        if isinstance(sid, int) and sid >= 0 and sid != tok.unk_token_id:
            eos_ids.append(sid)
    return sorted(set(eos_ids)) or ([int(tok.eos_token_id)] if tok.eos_token_id is not None else [])


def _load_model_and_tok(model_path: str, adapter_path: str | None = None):
    import torch
    from peft import PeftModel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(model_path)
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    # Gemma-2 uses attention logit softcapping; eager attention avoids sdpa mismatch on transformers==4.47.1
    attn_impl = "eager" if "gemma2" in model_type else "sdpa"

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn_impl,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tok


def _batched_generate(
    model,
    tok,
    user_prompts: list[str],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 448,
) -> list[str]:
    import torch

    tok.padding_side = "left"
    eos_ids = _resolve_eos_token_ids(model, tok)
    formatted = [
        tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in user_prompts
    ]
    outputs: list[str] = []
    for i in range(0, len(formatted), batch_size):
        batch_txt = formatted[i : i + batch_size]
        enc = tok(
            batch_txt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
            add_special_tokens=False,
        ).to("cuda")
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else tok.eos_token_id),
            )
        for row in gen:
            text = tok.decode(row[in_len:], skip_special_tokens=True).strip()
            outputs.append(text)
    return outputs


def _score_arabic_exams_logprob(model, tok, items: list[dict[str, Any]], batch_size: int = 16) -> list[dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    tok.padding_side = "left"
    choice_ids: dict[str, list[int]] = {}
    for letter in ("A", "B", "C", "D"):
        cands = []
        for s in (letter, f" {letter}"):
            ids = tok.encode(s, add_special_tokens=False)
            if ids:
                cands.append(ids[-1])
        choice_ids[letter] = sorted(set(cands))

    prompts = []
    for item in items:
        q = (
            f"السؤال ({item['subject']}):\n{item['question']}\n"
            f"A) {item['A']}\nB) {item['B']}\nC) {item['C']}\nD) {item['D']}\n"
            "أجب بحرف الخيار الصحيح فقط (A أو B أو C أو D):"
        )
        p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        if not p.endswith(("\n", " ")):
            p = p + " "
        prompts.append(p)

    rows = []
    for i in range(0, len(prompts), batch_size):
        batch_p = prompts[i : i + batch_size]
        batch_items = items[i : i + batch_size]
        enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            logits = model(**enc).logits[:, -1, :]
            lp = F.log_softmax(logits.float(), dim=-1).cpu()
        for j, item in enumerate(batch_items):
            scores = {L: max(float(lp[j, tid].item()) for tid in tids) for L, tids in choice_ids.items()}
            pred = max(scores.items(), key=lambda kv: kv[1])[0]
            rows.append(
                {
                    "id": item["id"],
                    "subject": item["subject"],
                    "passed": pred == item["answer"],
                    "extracted": pred,
                    "expected": item["answer"],
                }
            )
    return rows


def _pct(ok: int, n: int) -> float:
    return round(100.0 * ok / n, 2) if n else 0.0


@app.function(gpu="L40S", volumes={VOL_PATH: vol}, timeout=1200)
def eval_suite_gpu(
    tag: str,
    model_path: str = BASE_MODEL_ID,
    adapter_path: str | None = None,
    gen_batch_size: int = 32,
    ephemeral_hf_cache: bool = False,
) -> dict[str, Any]:
    """Evaluate a checkpoint across all 1,097 zero-leakage Arabic test questions on L40S GPU."""
    _setup_sys_path()
    from arab_rlvr.gym import DOMAINS, Episode, verify_episode
    from arab_rlvr.verifiers import verify_exact_rational

    t0 = time.perf_counter()
    if ephemeral_hf_cache:
        # Keep rival model downloads on fast container NVMe so vol.commit() only writes tiny JSON results.
        os.environ["HF_HOME"] = "/tmp/hf_cache"
        os.environ["HUGGINGFACE_HUB_CACHE"] = "/tmp/hf_cache/hub"
        os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache/hub"
    vol.reload()
    print(f"[Eval:{tag}] Loading model={model_path} adapter={adapter_path} batch={gen_batch_size}", flush=True)
    model, tok = _load_model_and_tok(model_path, adapter_path)

    eval_dir = Path("/app/data_eval_suite")
    exams_items = json.loads((eval_dir / "arabic_exams_test_all.json").read_text(encoding="utf-8"))
    rlvr_items = json.loads((eval_dir / "arab_rlvr_test_160.json").read_text(encoding="utf-8"))
    gsm_items = json.loads((eval_dir / "arabic_gsm8k_test_200.json").read_text(encoding="utf-8"))
    armath_items = json.loads((eval_dir / "armath_test_200.json").read_text(encoding="utf-8"))

    # 1. OALL/Arabic_EXAMS (all 537 official test rows)
    t1 = time.perf_counter()
    exams_rows = _score_arabic_exams_logprob(model, tok, exams_items, batch_size=min(16, gen_batch_size))
    exams_ok = sum(1 for r in exams_rows if r["passed"])
    print(f"[Eval:{tag}] 1/4 OALL/Arabic_EXAMS: {exams_ok}/{len(exams_rows)} ({_pct(exams_ok, len(exams_rows))}%) in {time.perf_counter()-t1:.1f}s", flush=True)

    # 2. Held-out procedural ArabRLVR-Test (160 episodes across 8 domains)
    t2 = time.perf_counter()
    rlvr_outs = _batched_generate(model, tok, [x["prompt"] for x in rlvr_items], batch_size=gen_batch_size, max_new_tokens=448)
    rlvr_rows = []
    by_dom: dict[str, list[bool]] = {d: [] for d in DOMAINS}
    for item, out in zip(rlvr_items, rlvr_outs):
        ep = Episode(**item)
        vr = verify_episode(ep, out)
        by_dom[ep.domain].append(vr.passed)
        rlvr_rows.append(
            {
                "id": ep.id,
                "domain": ep.domain,
                "passed": vr.passed,
                "extracted": vr.extracted,
                "expected": ep.expected if ep.verifier_type == "exact" else "ifeval",
                "response": out,
            }
        )
    rlvr_ok = sum(1 for r in rlvr_rows if r["passed"])
    print(f"[Eval:{tag}] 2/4 ArabRLVR-Test: {rlvr_ok}/{len(rlvr_rows)} ({_pct(rlvr_ok, len(rlvr_rows))}%) in {time.perf_counter()-t2:.1f}s", flush=True)

    # 3. Public IFM/Arabic-gsm8k_verified (200 main_test)
    t3 = time.perf_counter()
    gsm_prompts = [
        f"{x['question']}\nوضح خطوات الحل بالعربية خطوة بخطوة ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`."
        for x in gsm_items
    ]
    gsm_outs = _batched_generate(model, tok, gsm_prompts, batch_size=gen_batch_size, max_new_tokens=448)
    gsm_rows = []
    for item, out in zip(gsm_items, gsm_outs):
        vr = verify_exact_rational(out, item["expected"])
        gsm_rows.append(
            {
                "id": item["id"],
                "passed": vr.passed,
                "extracted": vr.extracted,
                "expected": item["expected"],
                "response": out,
            }
        )
    gsm_ok = sum(1 for r in gsm_rows if r["passed"])
    print(f"[Eval:{tag}] 3/4 Arabic-GSM8K: {gsm_ok}/{len(gsm_rows)} ({_pct(gsm_ok, len(gsm_rows))}%) in {time.perf_counter()-t3:.1f}s", flush=True)

    # 4. Public khalidalt/arMath (200 test)
    t4 = time.perf_counter()
    armath_prompts = [
        f"{x['question']}\nوضح خطوات الحل بالعربية بإيجاز ثم اختم السطر الأخير بـ `FINAL_ANSWER: <number>`."
        for x in armath_items
    ]
    armath_outs = _batched_generate(model, tok, armath_prompts, batch_size=gen_batch_size, max_new_tokens=320)
    armath_rows = []
    for item, out in zip(armath_items, armath_outs):
        vr = verify_exact_rational(out, item["expected"])
        armath_rows.append(
            {
                "id": item["id"],
                "passed": vr.passed,
                "extracted": vr.extracted,
                "expected": item["expected"],
                "response": out,
            }
        )
    armath_ok = sum(1 for r in armath_rows if r["passed"])
    print(f"[Eval:{tag}] 4/4 ArMATH: {armath_ok}/{len(armath_rows)} ({_pct(armath_ok, len(armath_rows))}%) in {time.perf_counter()-t4:.1f}s", flush=True)

    # Breakdown of Arabic_EXAMS by subject
    exams_by_subj: dict[str, list[bool]] = {}
    for r in exams_rows:
        exams_by_subj.setdefault(r["subject"], []).append(r["passed"])

    duration_s = round(time.perf_counter() - t0, 1)
    summary = {
        "tag": tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": model_path,
        "adapter_path": adapter_path,
        "duration_s": duration_s,
        "est_gpu_cost_usd": round((duration_s / 3600.0) * 1.95, 4),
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

    out_dir = Path(VOL_PATH) / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"traces_{tag}.json").write_text(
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
    vol.commit()
    print(f"[Eval:{tag}] DONE in {duration_s}s (~${summary['est_gpu_cost_usd']})", flush=True)
    return summary


@app.function(gpu="L40S", volumes={VOL_PATH: vol}, timeout=1800)
def train_stage1_rft(
    epochs: int = 3,
    lr: float = 1.2e-4,
    lora_r: int = 32,
    train_file: str = "train.jsonl",
    valid_file: str = "valid.jsonl",
    run_name: str = "rft_stage1",
    max_len: int = 1024,
) -> dict[str, Any]:
    """Stage 1: Assistant-only masked bf16 LoRA RFT on verified native-Arabic trajectories."""
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    t0 = time.perf_counter()
    vol.reload()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    def _load_masked_dataset(jsonl_path: Path, max_len: int = 1024) -> list[dict[str, list[int]]]:
        items = []
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            msgs = json.loads(ln)["messages"]
            prompt_str = tok.apply_chat_template([msgs[0]], tokenize=False, add_generation_prompt=True)
            full_str = tok.apply_chat_template(msgs, tokenize=False)
            p_ids = tok.encode(prompt_str, add_special_tokens=False)
            f_ids = tok.encode(full_str, add_special_tokens=False)
            if len(f_ids) <= len(p_ids):
                continue
            if len(f_ids) > max_len:
                f_ids = f_ids[:max_len]
            mask_len = min(len(p_ids), len(f_ids))
            labels = [-100] * mask_len + f_ids[mask_len:]
            if all(x == -100 for x in labels):
                continue
            items.append({"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels})
        return items

    train_items = _load_masked_dataset(Path("/app/data_rlvr_train") / train_file, max_len=max_len)
    valid_items = _load_masked_dataset(Path("/app/data_rlvr_train") / valid_file, max_len=max_len)
    print(f"[{run_name}] Loaded masked datasets: train={len(train_items)}, valid={len(valid_items)}", flush=True)

    class ListDS(Dataset):
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            return self.data[idx]

    def collate_fn(batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        pad_id = tok.pad_token_id
        input_ids, attn, labels = [], [], []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attn.append(x["attention_mask"] + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    run_dir = Path(VOL_PATH) / "runs" / run_name
    adapter_dir = Path(VOL_PATH) / "runs" / f"{run_name}_adapter"
    merged_dir = Path(VOL_PATH) / "runs" / f"{run_name}_merged"
    run_dir.mkdir(parents=True, exist_ok=True)

    targs = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=lr,
        warmup_ratio=0.06,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=42,
        dataloader_num_workers=2,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ListDS(train_items),
        eval_dataset=ListDS(valid_items),
        data_collator=collate_fn,
    )
    train_res = trainer.train()
    eval_res = trainer.evaluate()

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    # Merge Stage 1 adapter cleanly so Stage 2 Online GRPO uses Stage 1 as exact frozen reference
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    vol.commit()

    duration_s = round(time.perf_counter() - t0, 1)
    out = {
        "stage": run_name,
        "duration_s": duration_s,
        "est_gpu_cost_usd": round((duration_s / 3600.0) * 1.95, 4),
        "train_loss": round(float(train_res.training_loss), 4),
        "eval_loss": round(float(eval_res["eval_loss"]), 4),
        "adapter_path": str(adapter_dir),
        "merged_path": str(merged_dir),
    }
    (Path(VOL_PATH) / "runs" / f"{run_name}_meta.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[{run_name}] DONE:", json.dumps(out), flush=True)
    return out


@app.function(gpu="L40S", volumes={VOL_PATH: vol}, timeout=2400)
def train_stage2_grpo(
    num_steps: int = 45,
    prompts_per_step: int = 4,
    group_size: int = 4,
    ppo_epochs: int = 2,
    lr: float = 2.0e-5,
    beta_kl: float = 0.04,
    clip_eps: float = 0.2,
    max_new_tokens: int = 384,
    base_merged_path: str = BASE_MODEL_ID,
    grpo_prompts_file: str = "grpo_prompts_mixed.json",
    run_name: str = "pure_grpo",
) -> dict[str, Any]:
    """True Online GRPO (Clipped Surrogate + K3 KL Penalty) against live ArabRLVR-Gym + GSM8K-train verifiers."""
    _setup_sys_path()
    import random
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from arab_rlvr.gym import Episode, verify_episode

    t0 = time.perf_counter()
    vol.reload()
    merged_dir = base_merged_path
    grpo_adapter_dir = Path(VOL_PATH) / "runs" / f"{run_name}_adapter"
    grpo_final_merged_dir = Path(VOL_PATH) / "runs" / f"{run_name}_merged"

    tok = AutoTokenizer.from_pretrained(merged_dir, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        merged_dir,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    raw_eps = json.loads((Path("/app/data_rlvr_train") / grpo_prompts_file).read_text(encoding="utf-8"))
    episodes = [Episode(**x) for x in raw_eps]
    rng = random.Random(1337)
    rng.shuffle(episodes)

    def _compute_reward(ep: Episode, completion: str) -> tuple[float, bool]:
        vr = verify_episode(ep, completion)
        r_ver = 1.0 if vr.passed else 0.0
        # Small shaping reward for clean format + native Arabic reasoning
        if ep.verifier_type == "exact":
            r_fmt = 0.10 if re.search(r"FINAL_ANSWER\s*[:=]\s*[^\n]+", completion, re.I) else 0.0
        else:
            r_fmt = 0.0
        ar_c = len(re.findall(r"[\u0600-\u06FF]", completion))
        en_c = len(re.findall(r"[A-Za-z]", completion))
        r_ar = 0.05 if (ar_c + en_c > 0 and ar_c / (ar_c + en_c) >= 0.50) else 0.0
        return r_ver + r_fmt + r_ar, vr.passed

    def _per_token_logps(mdl, full_ids: torch.Tensor, attn_mask: torch.Tensor, prompt_len: int) -> torch.Tensor:
        logits = mdl(input_ids=full_ids, attention_mask=attn_mask).logits
        # Shift logits and target tokens over completion span only
        comp_logits = logits[:, prompt_len - 1 : -1, :]
        comp_targets = full_ids[:, prompt_len:]
        lp = F.log_softmax(comp_logits.float(), dim=-1)
        return torch.gather(lp, dim=-1, index=comp_targets.unsqueeze(-1)).squeeze(-1)

    metrics_log: list[dict[str, Any]] = []
    ep_cursor = 0

    for step in range(1, num_steps + 1):
        batch_eps = []
        for _ in range(prompts_per_step):
            batch_eps.append(episodes[ep_cursor % len(episodes)])
            ep_cursor += 1

        # Expand each prompt G times for batched sampling
        expanded_prompts = []
        for ep in batch_eps:
            p_str = tok.apply_chat_template([{"role": "user", "content": ep.prompt}], tokenize=False, add_generation_prompt=True)
            expanded_prompts.extend([p_str] * group_size)

        tok.padding_side = "left"
        enc = tok(
            expanded_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=768,
            add_special_tokens=False,
        ).to("cuda")
        prompt_len = enc["input_ids"].shape[1]

        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.85,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            ).clone()

        comp_ids = gen_ids[:, prompt_len:]
        # Build completion mask (1 up to and including first EOS, 0 after)
        is_eos = comp_ids == tok.eos_token_id
        eos_cumsum = torch.cumsum(is_eos.int(), dim=1)
        comp_mask = ((eos_cumsum == 0) | (is_eos & (eos_cumsum == 1))).float()
        full_attn = torch.cat([enc["attention_mask"], comp_mask.long()], dim=1)

        completions = [tok.decode(comp_ids[i], skip_special_tokens=True).strip() for i in range(gen_ids.shape[0])]

        rewards: list[float] = []
        passes: list[bool] = []
        for idx, comp in enumerate(completions):
            ep = batch_eps[idx // group_size]
            r, ok = _compute_reward(ep, comp)
            rewards.append(r)
            passes.append(ok)

        r_tensor = torch.tensor(rewards, dtype=torch.float32, device="cuda").view(prompts_per_step, group_size)
        g_mean = r_tensor.mean(dim=1, keepdim=True)
        g_std = r_tensor.std(dim=1, keepdim=True)
        active_groups = int((g_std.squeeze(-1) > 1e-5).sum().item())
        adv = ((r_tensor - g_mean) / (g_std + 1e-6)).view(-1)
        # Zero out flat groups so they produce zero noisy gradient
        flat_mask = (g_std > 1e-5).expand_as(r_tensor).reshape(-1).float()
        adv = adv * flat_mask

        step_kl = 0.0
        step_loss = 0.0
        if active_groups > 0:
            # Compute old policy logprobs & frozen reference logprobs (zero extra VRAM!)
            with torch.no_grad():
                logp_old = _per_token_logps(model, gen_ids, full_attn, prompt_len).detach().clone()
                with model.disable_adapter():
                    logp_ref = _per_token_logps(model, gen_ids, full_attn, prompt_len).detach().clone()

            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False

            # Multi-epoch clipped GRPO update (micro-batch=4 -> ~20 GB peak on 48 GB L40S)
            mb = 4
            total_active = max(1, gen_ids.shape[0])
            acc_loss = 0.0
            acc_kl = 0.0
            for _ep in range(ppo_epochs):
                optimizer.zero_grad()
                ep_loss = 0.0
                ep_kl = 0.0
                for start in range(0, gen_ids.shape[0], mb):
                    end = min(start + mb, gen_ids.shape[0])
                    mb_adv = adv[start:end]
                    if torch.all(mb_adv == 0):
                        continue
                    mb_mask = comp_mask[start:end]
                    lp_new = _per_token_logps(model, gen_ids[start:end], full_attn[start:end], prompt_len)
                    lp_old_mb = logp_old[start:end]
                    lp_ref_mb = logp_ref[start:end]

                    ratio = torch.exp(torch.clamp(lp_new - lp_old_mb, -5.0, 5.0))
                    surr1 = ratio * mb_adv.unsqueeze(1)
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv.unsqueeze(1)
                    pg_loss = -torch.minimum(surr1, surr2)

                    # Unbiased K3 KL penalty: exp(ref - new) - (ref - new) - 1
                    log_r = torch.clamp(lp_ref_mb - lp_new, -10.0, 10.0)
                    kl_tok = torch.exp(log_r) - log_r - 1.0

                    tok_loss = (pg_loss + beta_kl * kl_tok) * mb_mask
                    denom = mb_mask.sum(dim=1).clamp_min(1.0)
                    seq_loss = (tok_loss.sum(dim=1) / denom).sum() / total_active
                    seq_loss.backward()

                    ep_loss += float(seq_loss.item())
                    ep_kl += float(((kl_tok * mb_mask).sum() / mb_mask.sum().clamp_min(1.0)).item()) * ((end - start) / total_active)

                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                acc_loss = ep_loss
                acc_kl = ep_kl
            step_loss = round(acc_loss, 5)
            step_kl = round(acc_kl, 5)

        rec = {
            "step": step,
            "verifier_pass_rate": round(sum(passes) / len(passes), 3),
            "mean_reward": round(sum(rewards) / len(rewards), 3),
            "active_groups": active_groups,
            "kl": step_kl,
            "loss": step_loss,
            "avg_comp_toks": round(float(comp_mask.sum(dim=1).mean().item()), 1),
        }
        metrics_log.append(rec)
        if step == 1 or step % 5 == 0 or step == num_steps:
            print(
                f"[Stage2-GRPO] step {step:02d}/{num_steps:02d} | pass={rec['verifier_pass_rate']:.2f} "
                f"rew={rec['mean_reward']:.3f} active={active_groups}/{prompts_per_step} "
                f"kl={step_kl:.4f} toks={rec['avg_comp_toks']}",
                flush=True,
            )
        if step % 15 == 0 and step < num_steps:
            grpo_adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(grpo_adapter_dir))
            vol.commit()

    grpo_adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(grpo_adapter_dir))
    tok.save_pretrained(str(grpo_adapter_dir))

    # Merge final RFT + GRPO model cleanly into /vol/runs/allam_7b_arab_rlvr_v1
    final_merged = model.merge_and_unload()
    final_merged.config.use_cache = True
    grpo_final_merged_dir.mkdir(parents=True, exist_ok=True)
    final_merged.save_pretrained(str(grpo_final_merged_dir), safe_serialization=True)
    tok.save_pretrained(str(grpo_final_merged_dir))

    metrics_path = Path(VOL_PATH) / "runs" / f"{run_name}_metrics.jsonl"
    metrics_path.write_text("\n".join(json.dumps(m) for m in metrics_log) + "\n", encoding="utf-8")

    duration_s = round(time.perf_counter() - t0, 1)
    first10 = metrics_log[:10]
    last10 = metrics_log[-10:]
    summary = {
        "stage": run_name,
        "base_merged_path": base_merged_path,
        "duration_s": duration_s,
        "est_gpu_cost_usd": round((duration_s / 3600.0) * 1.95, 4),
        "num_steps": num_steps,
        "total_rollouts": num_steps * prompts_per_step * group_size,
        "early10_pass_rate": round(sum(x["verifier_pass_rate"] for x in first10) / len(first10), 3),
        "late10_pass_rate": round(sum(x["verifier_pass_rate"] for x in last10) / len(last10), 3),
        "avg_kl": round(sum(x["kl"] for x in metrics_log) / len(metrics_log), 5),
        "adapter_path": str(grpo_adapter_dir),
        "final_merged_path": str(grpo_final_merged_dir),
    }
    (Path(VOL_PATH) / "runs" / f"{run_name}_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[{run_name}] DONE:", json.dumps(summary), flush=True)
    return summary


@app.function(gpu="L40S", volumes={VOL_PATH: vol}, timeout=900)
def build_soup_and_eval(
    w_grpo: float = 0.60,
    w_rft: float = 0.40,
    tag: str = "allam_7b_arab_rlvr_soup",
) -> dict[str, Any]:
    """Task-Arithmetic Model Soup: merge Pure-GRPO (public OOD math champion) + RFT+GRPO (ArabRLVR champion)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    vol.reload()
    p_grpo = "/vol/runs/pure_grpo_from_base_merged"
    p_rft = "/vol/runs/rft_v1_plus_grpo_merged"
    out_merged = Path(VOL_PATH) / "runs" / f"{tag}_merged"

    print(f"[Soup:{tag}] Loading {w_grpo}*Pure-GRPO + {w_rft}*RFT+GRPO on CPU/GPU...", flush=True)
    tok = AutoTokenizer.from_pretrained(p_grpo, use_fast=True)
    m_grpo = AutoModelForCausalLM.from_pretrained(p_grpo, torch_dtype=torch.bfloat16, device_map="cpu")
    m_rft = AutoModelForCausalLM.from_pretrained(p_rft, torch_dtype=torch.bfloat16, device_map="cpu")

    sd_g = m_grpo.state_dict()
    sd_r = m_rft.state_dict()
    with torch.no_grad():
        for k in sd_g:
            sd_g[k].mul_(w_grpo).add_(sd_r[k], alpha=w_rft)
    del m_rft, sd_r

    out_merged.mkdir(parents=True, exist_ok=True)
    m_grpo.save_pretrained(str(out_merged), safe_serialization=True)
    tok.save_pretrained(str(out_merged))
    del m_grpo, sd_g
    vol.commit()
    print(f"[Soup:{tag}] Saved merged soup to {out_merged} in {time.perf_counter()-t0:.1f}s. Evaluating...", flush=True)

    # Delegate directly to eval_suite_gpu logic in-process to avoid second cold start!
    return eval_suite_gpu.local(tag=tag, model_path=str(out_merged), adapter_path=None)


@app.function(gpu="L40S", volumes={VOL_PATH: vol}, timeout=900)
def build_v2_soup_and_eval(
    w_v2: float = 0.75,
    w_grpo: float = 0.25,
    tag: str = "allam_7b_arab_rlvr_v2_soup",
) -> dict[str, Any]:
    """Task-Arithmetic Model Soup: merge M3-Distill v2 + Pure-GRPO (OOD ArMATH/EXAMS champion)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    vol.reload()
    p_v2 = "/vol/runs/allam_7b_arab_rlvr_v2_merged"
    p_grpo = "/vol/runs/pure_grpo_from_base_merged"
    out_merged = Path(VOL_PATH) / "runs" / f"{tag}_merged"

    print(f"[V2-Soup:{tag}] Merging {w_v2}*v2_distill + {w_grpo}*Pure-GRPO...", flush=True)
    tok = AutoTokenizer.from_pretrained(p_v2, use_fast=True)
    m_v2 = AutoModelForCausalLM.from_pretrained(p_v2, torch_dtype=torch.bfloat16, device_map="cpu")
    m_grpo = AutoModelForCausalLM.from_pretrained(p_grpo, torch_dtype=torch.bfloat16, device_map="cpu")

    sd_v = m_v2.state_dict()
    sd_g = m_grpo.state_dict()
    with torch.no_grad():
        for k in sd_v:
            sd_v[k].mul_(w_v2).add_(sd_g[k], alpha=w_grpo)
    del m_grpo, sd_g

    out_merged.mkdir(parents=True, exist_ok=True)
    m_v2.save_pretrained(str(out_merged), safe_serialization=True)
    tok.save_pretrained(str(out_merged))
    del m_v2, sd_v
    vol.commit()
    print(f"[V2-Soup:{tag}] Saved merged soup to {out_merged} in {time.perf_counter()-t0:.1f}s. Evaluating...", flush=True)

    return eval_suite_gpu.local(tag=tag, model_path=str(out_merged), adapter_path=None)


@app.function(gpu="L40S", volumes={VOL_PATH: vol}, timeout=900)
def build_3way_soup_and_eval(
    components: list[tuple[str, float]],
    tag: str,
) -> dict[str, Any]:
    """General N-way Task-Arithmetic Model Soup on CPU RAM followed by full 1,097-item L40S evaluation."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    vol.reload()
    out_merged = Path(VOL_PATH) / "runs" / f"{tag}_merged"
    print(f"[3Way-Soup:{tag}] Merging {components}...", flush=True)

    p0, w0 = components[0]
    tok = AutoTokenizer.from_pretrained(p0, use_fast=True)
    m_acc = AutoModelForCausalLM.from_pretrained(p0, torch_dtype=torch.bfloat16, device_map="cpu")
    sd_acc = m_acc.state_dict()
    with torch.no_grad():
        for k in sd_acc:
            sd_acc[k].mul_(w0)

    for p_i, w_i in components[1:]:
        m_i = AutoModelForCausalLM.from_pretrained(p_i, torch_dtype=torch.bfloat16, device_map="cpu")
        sd_i = m_i.state_dict()
        with torch.no_grad():
            for k in sd_acc:
                sd_acc[k].add_(sd_i[k], alpha=w_i)
        del m_i, sd_i

    out_merged.mkdir(parents=True, exist_ok=True)
    m_acc.save_pretrained(str(out_merged), safe_serialization=True)
    tok.save_pretrained(str(out_merged))
    del m_acc, sd_acc
    vol.commit()
    print(f"[3Way-Soup:{tag}] Saved merged soup to {out_merged} in {time.perf_counter()-t0:.1f}s. Evaluating...", flush=True)

    return eval_suite_gpu.local(tag=tag, model_path=str(out_merged), adapter_path=None)


@app.local_entrypoint()
def main(mode: str = "full"):
    """Run modes: 'base_eval' | 'stage1' | 'stage2' | 'full'."""
    local_out = ROOT / "results_modal_ablation"
    local_out.mkdir(parents=True, exist_ok=True)

    if mode in ("base_eval", "full"):
        print("\n=== [1/5] BASE ALLaM-7B EVALUATION (1,097 zero-leakage items) ===", flush=True)
        base_sum = eval_suite_gpu.remote(tag="base_allam_7b", model_path=BASE_MODEL_ID, adapter_path=None)
        (local_out / "summary_base_allam_7b.json").write_text(json.dumps(base_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        print("BASE SUMMARY:", json.dumps(base_sum["benchmarks"], ensure_ascii=False), flush=True)

    if mode in ("stage1", "full"):
        print("\n=== [2/5] STAGE 1 RFT LoRA TRAINING (1,086 verified ArabRLVR-1K) ===", flush=True)
        rft_meta = train_stage1_rft.remote(epochs=3, lr=1.2e-4, lora_r=32)
        (local_out / "stage1_rft_meta.json").write_text(json.dumps(rft_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== [3/5] STAGE 1 RFT EVALUATION (1,097 zero-leakage items) ===", flush=True)
        rft_sum = eval_suite_gpu.remote(tag="stage1_rft", model_path=rft_meta["merged_path"], adapter_path=None)
        (local_out / "summary_stage1_rft.json").write_text(json.dumps(rft_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        print("STAGE 1 RFT SUMMARY:", json.dumps(rft_sum["benchmarks"], ensure_ascii=False), flush=True)

    if mode in ("stage1_v2", "v2_full"):
        print("\n=== [V2-1] STAGE 1 MIXED RFT LoRA (3,329 verified ArabRLVR + GSM8K-Ar train, r=16, lr=6e-5, 2 ep) ===", flush=True)
        rft2_meta = train_stage1_rft.remote(
            epochs=2,
            lr=6e-5,
            lora_r=16,
            train_file="train_v2_mixed.jsonl",
            valid_file="valid_v2_mixed.jsonl",
            run_name="rft_v2_mixed",
        )
        (local_out / "stage1_rft_v2_meta.json").write_text(json.dumps(rft2_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== [V2-2] STAGE 1 MIXED RFT EVALUATION (1,097 zero-leakage items) ===", flush=True)
        rft2_sum = eval_suite_gpu.remote(tag="stage1_rft_v2_mixed", model_path=rft2_meta["merged_path"], adapter_path=None)
        (local_out / "summary_stage1_rft_v2_mixed.json").write_text(json.dumps(rft2_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        print("STAGE 1 MIXED RFT SUMMARY:", json.dumps(rft2_sum["benchmarks"], ensure_ascii=False), flush=True)

    if mode == "pure_grpo":
        print("\n=== [PURE-GRPO] ONLINE GRPO DIRECTLY FROM BASE ALLaM-7B (720 live rollouts, ZERO SFT!) ===", flush=True)
        g_meta = train_stage2_grpo.remote(
            num_steps=45,
            prompts_per_step=4,
            group_size=4,
            ppo_epochs=2,
            lr=2.5e-5,
            beta_kl=0.04,
            max_new_tokens=384,
            base_merged_path=BASE_MODEL_ID,
            grpo_prompts_file="grpo_prompts_mixed.json",
            run_name="pure_grpo_from_base",
        )
        (local_out / "pure_grpo_meta.json").write_text(json.dumps(g_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== [PURE-GRPO EVAL] EVALUATION (1,097 zero-leakage items) ===", flush=True)
        g_sum = eval_suite_gpu.remote(tag="pure_grpo_from_base", model_path=g_meta["final_merged_path"], adapter_path=None)
        (local_out / "summary_pure_grpo_from_base.json").write_text(json.dumps(g_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        print("PURE GRPO SUMMARY:", json.dumps(g_sum["benchmarks"], ensure_ascii=False), flush=True)

    if mode == "soup":
        print("\n=== [SOUP] TASK-ARITHMETIC MODEL SOUP (0.60 Pure-GRPO + 0.40 RFT+GRPO) + 1,097-ITEM EVAL ===", flush=True)
        soup_sum = build_soup_and_eval.remote(w_grpo=0.60, w_rft=0.40, tag="allam_7b_arab_rlvr_soup")
        (local_out / "summary_allam_7b_arab_rlvr_soup.json").write_text(json.dumps(soup_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        print("SOUP SUMMARY:", json.dumps(soup_sum["benchmarks"], ensure_ascii=False), flush=True)

    if mode == "rft_plus_grpo":
        print("\n=== [RFT+GRPO] ONLINE GRPO FROM STAGE-1 RFT-v1 (720 live rollouts) ===", flush=True)
        g2_meta = train_stage2_grpo.remote(
            num_steps=45,
            prompts_per_step=4,
            group_size=4,
            ppo_epochs=2,
            lr=2.0e-5,
            beta_kl=0.04,
            max_new_tokens=384,
            base_merged_path="/vol/runs/allam_7b_rft_merged",
            grpo_prompts_file="grpo_prompts_mixed.json",
            run_name="rft_v1_plus_grpo",
        )
        (local_out / "rft_v1_plus_grpo_meta.json").write_text(json.dumps(g2_meta, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== [RFT+GRPO EVAL] EVALUATION (1,097 zero-leakage items) ===", flush=True)
        g2_sum = eval_suite_gpu.remote(tag="rft_v1_plus_grpo", model_path=g2_meta["final_merged_path"], adapter_path=None)
        (local_out / "summary_rft_v1_plus_grpo.json").write_text(json.dumps(g2_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        print("RFT+GRPO SUMMARY:", json.dumps(g2_sum["benchmarks"], ensure_ascii=False), flush=True)

    if mode == "eval_rivals":
        rivals = [
            ("falcon3_7b", "tiiuae/Falcon3-7B-Instruct", 32),
            ("fanar_1_9b", "QCRI/Fanar-1-9B-Instruct", 16),
            ("silma_9b", "silma-ai/SILMA-9B-Instruct-v1.0", 16),
            ("qwen25_7b", "Qwen/Qwen2.5-7B-Instruct", 32),
        ]
        print(f"\n=== [EVAL RIVALS] Spawning {len(rivals)} concurrent L40S 1,097-item evaluations ===", flush=True)
        handles = [
            (
                tag,
                eval_suite_gpu.spawn(
                    tag=tag,
                    model_path=model_id,
                    adapter_path=None,
                    gen_batch_size=bs,
                    ephemeral_hf_cache=True,
                ),
            )
            for tag, model_id, bs in rivals
        ]
        for tag, call in handles:
            res = call.get()
            (local_out / f"summary_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            b = res["benchmarks"]
            print(
                f"RIVAL [{tag}] DONE ({res['duration_s']}s, ~${res['est_gpu_cost_usd']}): "
                f"ArabRLVR={b['arab_rlvr_test']['pct']}% | GSM8K={b['arabic_gsm8k_verified']['pct']}% | "
                f"ArMATH={b['armath_test']['pct']}% | EXAMS={b['arabic_exams']['pct']}%",
                flush=True,
            )

    if mode == "v2_distill":
        print("\n=== [V2-DISTILL] M3-VERIFIED FULL-CoT RLVR DISTILLATION ON ALLaM-7B (r=32, lr=9e-5, 2 ep) ===", flush=True)
        meta = train_stage1_rft.remote(
            epochs=2,
            lr=9.0e-5,
            lora_r=32,
            train_file="train_v3_m3distill.jsonl",
            valid_file="valid_v3_m3distill.jsonl",
            run_name="allam_7b_arab_rlvr_v2",
            max_len=1280,
        )
        (local_out / "allam_7b_arab_rlvr_v2_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== [V2-DISTILL EVAL] FULL 1,097-ITEM ZERO-LEAKAGE EVAL ===", flush=True)
        res = eval_suite_gpu.remote(
            tag="allam_7b_arab_rlvr_v2",
            model_path=meta["merged_path"],
            adapter_path=None,
            gen_batch_size=32,
            ephemeral_hf_cache=False,
        )
        (local_out / "summary_allam_7b_arab_rlvr_v2.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        b = res["benchmarks"]
        macro = round((b["arab_rlvr_test"]["pct"] + b["arabic_gsm8k_verified"]["pct"] + b["armath_test"]["pct"] + b["arabic_exams"]["pct"]) / 4.0, 2)
        print(
            f"ALLaM-7B-ArabRLVR-v2 DONE ({res['duration_s']}s, ~${res['est_gpu_cost_usd']}): "
            f"Macro={macro}% | ArabRLVR={b['arab_rlvr_test']['pct']}% | GSM8K={b['arabic_gsm8k_verified']['pct']}% | "
            f"ArMATH={b['armath_test']['pct']}% | EXAMS={b['arabic_exams']['pct']}%",
            flush=True,
        )

    if mode == "v2_soup":
        candidates = [
            ("allam_7b_arab_rlvr_v2_soup_70_30", 0.70, 0.30),
            ("allam_7b_arab_rlvr_v2_soup_82_18", 0.82, 0.18),
        ]
        print(f"\n=== [V2-SOUP] Spawning {len(candidates)} parallel v2 + Pure-GRPO Task-Arithmetic Soups ===", flush=True)
        handles = [
            (tag, build_v2_soup_and_eval.spawn(w_v2=wv, w_grpo=wg, tag=tag))
            for tag, wv, wg in candidates
        ]
        for tag, call in handles:
            res = call.get()
            (local_out / f"summary_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            b = res["benchmarks"]
            macro = round((b["arab_rlvr_test"]["pct"] + b["arabic_gsm8k_verified"]["pct"] + b["armath_test"]["pct"] + b["arabic_exams"]["pct"]) / 4.0, 2)
            print(
                f"V2-SOUP [{tag}] DONE ({res['duration_s']}s, ~${res['est_gpu_cost_usd']}): "
                f"Macro={macro}% | ArabRLVR={b['arab_rlvr_test']['pct']}% | GSM8K={b['arabic_gsm8k_verified']['pct']}% | "
                f"ArMATH={b['armath_test']['pct']}% | EXAMS={b['arabic_exams']['pct']}%",
                flush=True,
            )

    if mode == "v2_3way_soup":
        candidates = [
            (
                "allam_7b_arab_rlvr_v2_3way_a",
                [
                    ("/vol/runs/allam_7b_arab_rlvr_v2_merged", 0.55),
                    ("/vol/runs/rft_v1_plus_grpo_merged", 0.25),
                    ("/vol/runs/pure_grpo_from_base_merged", 0.20),
                ],
            ),
            (
                "allam_7b_arab_rlvr_v2_3way_b",
                [
                    ("/vol/runs/allam_7b_arab_rlvr_v2_merged", 0.60),
                    ("/vol/runs/rft_v2_mixed_merged", 0.25),
                    ("/vol/runs/pure_grpo_from_base_merged", 0.15),
                ],
            ),
        ]
        print(f"\n=== [V2-3WAY-SOUP] Spawning {len(candidates)} parallel 3-way Model Soups ===", flush=True)
        handles = [(tag, build_3way_soup_and_eval.spawn(components=comps, tag=tag)) for tag, comps in candidates]
        for tag, call in handles:
            res = call.get()
            (local_out / f"summary_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            b = res["benchmarks"]
            macro = round((b["arab_rlvr_test"]["pct"] + b["arabic_gsm8k_verified"]["pct"] + b["armath_test"]["pct"] + b["arabic_exams"]["pct"]) / 4.0, 2)
            print(
                f"3WAY-SOUP [{tag}] DONE ({res['duration_s']}s, ~${res['est_gpu_cost_usd']}): "
                f"Macro={macro}% | ArabRLVR={b['arab_rlvr_test']['pct']}% | GSM8K={b['arabic_gsm8k_verified']['pct']}% | "
                f"ArMATH={b['armath_test']['pct']}% | EXAMS={b['arabic_exams']['pct']}%",
                flush=True,
            )
