"""One-command Modal CPU uploader to publish ALLaM-7B-ArabRLVR-v1 & ArabRLVR-1K directly to Hugging Face Hub.

Runs on cheap CPU (~$0.01, ~45 seconds) straight from Modal Volume `arab-rlvr-vol` -> Hugging Face Hub.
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

MODEL_CARD = """---
base_model: humain-ai/ALLaM-7B-Instruct-preview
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

Post-trained from [`humain-ai/ALLaM-7B-Instruct-preview`](https://huggingface.co/humain-ai/ALLaM-7B-Instruct-preview) (`7b-alpha-v2.33.0.30`) using **ArabRLVR** — an 8-domain zero-contamination procedural Arabic & Sovereign Saudi RLVR environment (`Z3`, exact rational arithmetic, deterministic `Ar-IFEval`) combining **Pure On-Policy GRPO** (`720` live verifier-scored rollouts) and **Cold-Start RFT + Online GRPO** via Task-Arithmetic Model Soup (`0.60` Pure-GRPO + `0.40` RFT+GRPO).

Code, procedural gym, and full 6-way ablation traces: https://github.com/abdulrahimiqbal/arab-rlvr

## Headline Results (`n = 1,097` Zero-Leakage Test Items, Greedy Decoding)

| Benchmark | Base `ALLaM-7B-Instruct` | **`ALLaM-7B-ArabRLVR-v1`** | Delta |
| :--- | :---: | :---: | :---: |
| **`IFM/Arabic-gsm8k_verified` (`n=200`, `main_test`)** | 111/200 (55.50%) | **122/200 (61.00%)** | **+5.50 pp** |
| **`OALL/Arabic_EXAMS` (`n=537`, full `test`, 100% OOD)** | 293/537 (54.56%) | **298/537 (55.49%)** | **+0.93 pp** (+6 / -1) |
| **`ArabRLVR-Test` (`n=160`, unseen procedural seeds)** | 35/160 (21.88%) | **52/160 (32.50%)** | **+10.62 pp** (`p = 0.0060`) |
| **`khalidalt/arMath` (`n=200`, `test`, 100% OOD)** | 165/200 (82.50%) | 162/200 (81.00%) | -1.50 pp |
| **Aggregate (`n = 1,097`)** | 604/1097 (55.06%) | **634/1097 (57.79%)** | **+2.73 pp (`p = 0.0140`)** |

See full 6-way ablation (including `ALLaM-7B-Zero-GRPO` at `88.0%` on `ArMATH` and `Stage 1 RFT` at `55.0%` on `ArabRLVR-Test`) in [`ALLAM_7B_ARABRLVR_REPORT.md`](https://github.com/abdulrahimiqbal/arab-rlvr/blob/main/ALLAM_7B_ARABRLVR_REPORT.md).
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

`1,180` strictly verifier-checked (`reward == 1.0`) native-Arabic reasoning episodes across 8 procedural domains (`qudrat_multi_step`, `number_theory_mod`, `combinatorics_prob`, `saudi_zatca_finance`, `saudi_labor_mirath_zakat`, `z3_optimization`, `arabic_orthography_abjad`, `arabic_ifeval_constraints`). Every row passed exact deterministic verification (`fractions.Fraction`, `z3-solver`, or deterministic `Ar-IFEval` constraint checks).

Full gym code & 6-way `ALLaM-7B` ablation: https://github.com/abdulrahimiqbal/arab-rlvr
"""


@app.function(cpu=4, memory=8192, volumes={VOL_PATH: vol}, timeout=900)
def upload_all(hf_token: str, namespace: str = "Rahimiqbal") -> dict[str, str]:
    from huggingface_hub import HfApi

    vol.reload()
    api = HfApi(token=hf_token)

    model_repo = f"{namespace}/ALLaM-7B-ArabRLVR-v1"
    ds_repo = f"{namespace}/ArabRLVR-1K"

    # 1. Upload Dataset ArabRLVR-1K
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
    print(f"Uploaded dataset: https://huggingface.co/datasets/{ds_repo}", flush=True)

    # 2. Upload full merged ALLaM-7B-ArabRLVR-v1 model directly from Modal Volume
    model_dir = Path(VOL_PATH) / "runs" / "allam_7b_arab_rlvr_soup_merged"
    assert model_dir.exists(), f"Missing {model_dir}"
    (model_dir / "README.md").write_text(MODEL_CARD, encoding="utf-8")
    api.create_repo(repo_id=model_repo, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=model_repo,
        repo_type="model",
    )
    print(f"Uploaded model: https://huggingface.co/{model_repo}", flush=True)

    return {
        "model_url": f"https://huggingface.co/{model_repo}",
        "dataset_url": f"https://huggingface.co/datasets/{ds_repo}",
    }


@app.local_entrypoint()
def main(namespace: str = "Rahimiqbal"):
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Set HF_TOKEN=<your_hf_write_token> in the environment before running.")
    res = upload_all.remote(hf_token=token, namespace=namespace)
    print("PUBLISHED:", res)
