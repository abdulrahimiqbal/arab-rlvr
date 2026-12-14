#!/usr/bin/env python3
"""Reproducible MLX QLoRA RLVR post-training launcher for humain-ai/ALLaM-7B-Instruct-preview."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MLX QLoRA RLVR training on ALLaM-7B-Instruct-MLX-4bit.")
    parser.add_argument("--model", default="ahmedandaloes/ALLaM-7B-Instruct-MLX-4bit")
    parser.add_argument("--data", default=str(ROOT / "data_rlvr_train"))
    parser.add_argument("--adapter-path", default=str(ROOT / "adapters" / "allam-7b-arab-rlvr-v1"))
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-seq-length", type=int, default=768)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--steps-per-eval", type=int, default=50)
    parser.add_argument("--resume-adapter", default="")
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_path).resolve()
    adapter_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", args.model,
        "--train",
        "--data", str(Path(args.data).resolve()),
        "--fine-tune-type", "lora",
        "--optimizer", "adamw",
        "--mask-prompt",
        "--num-layers", str(args.num_layers),
        "--batch-size", str(args.batch_size),
        "--grad-accumulation-steps", str(args.grad_accum),
        "--iters", str(args.iters),
        "--learning-rate", str(args.lr),
        "--val-batches", "12",
        "--steps-per-report", "10",
        "--steps-per-eval", str(args.steps_per_eval),
        "--save-every", str(args.save_every),
        "--max-seq-length", str(args.max_seq_length),
        "--grad-checkpoint",
        "--clear-cache-threshold", "256",
        "--adapter-path", str(adapter_dir),
        "--seed", "42",
    ]
    if args.resume_adapter:
        cmd.extend(["--resume-adapter-file", args.resume_adapter])

    print("[MLX-QLoRA-RLVR] Launching:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd)
    dt = round(time.perf_counter() - t0, 1)
    meta = {
        "returncode": proc.returncode,
        "duration_s": dt,
        "model": args.model,
        "data": args.data,
        "adapter_path": str(adapter_dir),
        "iters": args.iters,
        "num_layers": args.num_layers,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "max_seq_length": args.max_seq_length,
    }
    (adapter_dir / "train_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[MLX-QLoRA-RLVR] Finished rc={proc.returncode} in {dt}s", flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
