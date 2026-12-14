"""One-command Modal CPU uploader to publish ALLaM-7B-ArabRLVR-v1, ALLaM-7B-Zero-GRPO, & ArabRLVR-1K to Hugging Face Hub.

Runs on CPU straight from Modal Volume `arab-rlvr-vol` -> Hugging Face Hub.
Usage:
    HF_TOKEN="hf_..." .venv/bin/modal run modal_train/push_to_hf_modal.py
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

VOL_PATH = "/vol"
ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.26.0")
    .add_local_file(str(ROOT / "ALLAM_7B_ARABRLVR_REPORT.md"), remote_path="/app/ALLAM_7B_ARABRLVR_REPORT.md")
    .add_local_file(str(ROOT / "data_rlvr_train" / "verified_episodes.jsonl"), remote_path="/app/verified_episodes.jsonl")
)

app = modal.App("arab-rlvr-hf-publisher", image=image)
vol = modal.Volume.from_name("arab-rlvr-vol", create_if_missing=False)

MODEL_CARD_V1 = """---
base_model: humain-ai/ALLaM-7B-Instruct-preview
datasets:
- Rahimiqbal/ArabRLVR-1K
library_name: transformers
license: apache-2.0
language:
- ar
- en
pipeline_tag: text-generation
tags:
- allam
- humain
- arabic
- rlvr
- grpo
- saudi
- math
- reasoning
---

# ALLaM-7B-ArabRLVR-v1

Post-trained from [`humain-ai/ALLaM-7B-Instruct-preview`](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview) (`7b-alpha-v2.33.0.30`) using **ArabRLVR** — an 8-domain zero-contamination procedural Arabic & Sovereign Saudi RLVR environment (`Z3 SMT`, `Lean 4.36.0`, exact zero-float rational arithmetic, Saudi Qudrat, ZATCA VAT/RETT, Saudi Labor Law Articles 84–85, Mirath, Zakat, Arabic orthography/Abjad, and deterministic `Ar-IFEval` constraints).

`ALLaM-7B-ArabRLVR-v1` combines **Pure On-Policy GRPO** (`720` live verifier-scored rollouts, clipped surrogate + K3 KL penalty) with **Cold-Start RFT + Online GRPO** via Task-Arithmetic Model Soup (`0.60` Pure-GRPO + `0.40` RFT+GRPO), achieving super-additive gains over both parent checkpoints on `IFM/Arabic-gsm8k_verified` and `OALL/Arabic_EXAMS`.

- **Code, Procedural Gym & Full 6-Way Ablation:** https://github.com/abdulrahimiqbal/arab-rlvr
- **Verifier-Checked Training Dataset:** https://huggingface.co/datasets/Rahimiqbal/ArabRLVR-1K
- **Pure Zero-SFT GRPO Adapter (`88.0%` `ArMATH` OOD):** https://huggingface.co/Rahimiqbal/ALLaM-7B-Zero-GRPO

## Headline Results (`n = 1,097` Zero-Leakage Test Items, Greedy Decoding)

| Benchmark | Base `ALLaM-7B-Instruct` | **`ALLaM-7B-ArabRLVR-v1`** | Delta | Exact McNemar `p` |
| :--- | :---: | :---: | :---: | :---: |
| **`IFM/Arabic-gsm8k_verified` (`n=200`, `main_test`)** | 111/200 (55.50%) | **122/200 (61.00%)** | **+5.50 pp** | `0.2000` |
| **`OALL/Arabic_EXAMS` (`n=537`, full `test`, 100% OOD)** | 293/537 (54.56%) | **298/537 (55.49%)** | **+0.93 pp** (+6 / -1) | `0.1250` |
| **`ArabRLVR-Test` (`n=160`, unseen procedural seeds)** | 35/160 (21.88%) | **52/160 (32.50%)** | **+10.62 pp** (+26 / -9) | **`0.0060`** |
| **`khalidalt/arMath` (`n=200`, `test`, 100% OOD)** | 165/200 (82.50%) | 162/200 (81.00%) | -1.50 pp | `0.7428` |
| **Aggregate (`n = 1,097`)** | 604/1097 (55.06%) | **634/1097 (57.79%)** | **+2.73 pp** (+85 / -55) | **`0.0140`** |

## Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Rahimiqbal/ALLaM-7B-ArabRLVR-v1"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "اشترى خالد 12 صندوقاً في كل صندوق 15 علبة، وباع منها 45 علبة، كم علبة بقيت؟ وضح خطوات الحل بالعربية ثم اختم بـ FINAL_ANSWER: <integer>"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=384, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
"""

MODEL_CARD_ZERO_GRPO = """---
base_model: humain-ai/ALLaM-7B-Instruct-preview
library_name: peft
license: apache-2.0
language:
- ar
- en
pipeline_tag: text-generation
tags:
- allam
- humain
- arabic
- rlvr
- grpo
- lora
- math
---

# ALLaM-7B-Zero-GRPO (Pure On-Policy RLVR LoRA Adapter)

Pure on-policy **GRPO** (zero SFT, zero distillation, clipped surrogate + K3 KL `beta=0.04`, `720` live verifier-scored rollouts) trained directly on [`humain-ai/ALLaM-7B-Instruct-preview`](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview) (`7b-alpha-v2.33.0.30`) using the **ArabRLVR** procedural verifier gym.

- **Code & Full 6-Way Ablation:** https://github.com/abdulrahimiqbal/arab-rlvr
- **Merged Generalist Checkpoint (`61.0%` Arabic-GSM8K / `55.49%` OALL/Arabic_EXAMS):** https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v1

## Public Out-of-Distribution Benchmark Results (`n = 937` Public Items)

| Public Benchmark | Base `ALLaM-7B-Instruct` | **`ALLaM-7B-Zero-GRPO`** | Delta |
| :--- | :---: | :---: | :---: |
| **`khalidalt/arMath` (`n=200`, `test`, 100% OOD)** | 165/200 (82.50%) | **176/200 (88.00%)** | **+5.50 pp** (+19 / -8, `p = 0.052`) |
| **`IFM/Arabic-gsm8k_verified` (`n=200`, `main_test`)** | 111/200 (55.50%) | **115/200 (57.50%)** | **+2.00 pp** |
| **`OALL/Arabic_EXAMS` (`n=537`, full `test`, 100% OOD)** | 293/537 (54.56%) | **294/537 (54.75%)** | **+0.19 pp** (zero forgetting) |

## Usage

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("humain-ai/ALLaM-7B-Instruct-preview", torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "Rahimiqbal/ALLaM-7B-Zero-GRPO")
tok = AutoTokenizer.from_pretrained("humain-ai/ALLaM-7B-Instruct-preview")
```
"""

DATASET_CARD = """---
license: apache-2.0
language:
- ar
task_categories:
- text-generation
- question-answering
tags:
- arabic
- rlvr
- reasoning
- math
- saudi
- z3
---

# ArabRLVR-1K

`1,180` strictly verifier-checked (`reward == 1.0`) native-Arabic reasoning episodes across 8 procedural domains:
- `qudrat_multi_step` (`267`) — Saudi Qudrat multi-step quantitative math
- `saudi_labor_mirath_zakat` (`180`) — Saudi Labor Law Art. 84–85 EOSB, Islamic Inheritance (*Mirath*), and mixed-asset Zakat
- `arabic_orthography_abjad` (`150`) — Character-level Arabic spelling & Eastern Abjad (`حساب الجمل`)
- `saudi_zatca_finance` (`140`) — Forward/inverse `15%` ZATCA VAT & `5%` RETT citizen first-home exemption
- `arabic_ifeval_constraints` (`121`) — Deterministic multi-constraint Arabic instruction following (`Ar-IFEval` style)
- `combinatorics_prob` (`120`) — Bounded counting & exact rational probability `p/q`
- `number_theory_mod` (`118`) — Modular exponentiation, CRT systems, inclusion-exclusion, Legendre `v_p`
- `z3_optimization` (`84`) — Z3-verified integer linear allocation & Saudi logistics shortest paths

Every row passed exact deterministic verification (`fractions.Fraction`, `z3-solver`, or strict Python `Ar-IFEval` checks) and is mathematically disjoint from held-out `ArabRLVR-Test` (`seed_offset=900_000`) and all public benchmarks (`IFM/Arabic-gsm8k_verified`, `khalidalt/arMath`, `OALL/Arabic_EXAMS`).

- **Procedural Gym & Full 6-Way Ablation:** https://github.com/abdulrahimiqbal/arab-rlvr
- **Post-Trained Model (`ALLaM-7B-ArabRLVR-v1`):** https://huggingface.co/Rahimiqbal/ALLaM-7B-ArabRLVR-v1
"""


@app.function(cpu=4, memory=8192, volumes={VOL_PATH: vol}, timeout=900)
def upload_all(hf_token: str, namespace: str = "Rahimiqbal") -> dict[str, str]:
    from huggingface_hub import HfApi

    vol.reload()
    api = HfApi(token=hf_token)

    ds_repo = f"{namespace}/ArabRLVR-1K"
    v1_repo = f"{namespace}/ALLaM-7B-ArabRLVR-v1"
    zero_repo = f"{namespace}/ALLaM-7B-Zero-GRPO"

    # 1. Dataset ArabRLVR-1K
    api.create_repo(repo_id=ds_repo, repo_type="dataset", exist_ok=True)
    api.upload_file(
        path_or_fileobj="/app/verified_episodes.jsonl",
        path_in_repo="train.jsonl",
        repo_id=ds_repo,
        repo_type="dataset",
    )
    api.upload_file(
        path_or_fileobj=DATASET_CARD.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=ds_repo,
        repo_type="dataset",
    )
    print(f"[1/3] Uploaded dataset: https://huggingface.co/datasets/{ds_repo}", flush=True)

    # 2. Pure Online GRPO LoRA Adapter (ALLaM-7B-Zero-GRPO)
    zero_dir = Path(VOL_PATH) / "runs" / "pure_grpo_from_base_adapter"
    assert zero_dir.exists(), f"Missing {zero_dir}"
    (zero_dir / "README.md").write_text(MODEL_CARD_ZERO_GRPO, encoding="utf-8")
    api.create_repo(repo_id=zero_repo, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(zero_dir), repo_id=zero_repo, repo_type="model")
    print(f"[2/3] Uploaded Zero-GRPO adapter: https://huggingface.co/{zero_repo}", flush=True)

    # 3. Full merged ALLaM-7B-ArabRLVR-v1 Model Soup
    model_dir = Path(VOL_PATH) / "runs" / "allam_7b_arab_rlvr_soup_merged"
    assert model_dir.exists(), f"Missing {model_dir}"
    (model_dir / "README.md").write_text(MODEL_CARD_V1, encoding="utf-8")
    api.create_repo(repo_id=v1_repo, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(model_dir), repo_id=v1_repo, repo_type="model")
    print(f"[3/3] Uploaded merged model: https://huggingface.co/{v1_repo}", flush=True)

    return {
        "dataset_url": f"https://huggingface.co/datasets/{ds_repo}",
        "zero_grpo_url": f"https://huggingface.co/{zero_repo}",
        "model_v1_url": f"https://huggingface.co/{v1_repo}",
    }


@app.local_entrypoint()
def main(namespace: str = "Rahimiqbal"):
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set HF_TOKEN=<your_hf_write_token> in the environment before running.")
    res = upload_all.remote(hf_token=token, namespace=namespace)
    print("PUBLISHED:", res)
