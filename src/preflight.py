#!/usr/bin/env python3
"""C-NEG preflight: find out what actually works before burning a GPU hour.

Run this INSIDE each grounder's conda env, on a compute node (not the login
node -- GPU checks need a GPU):

    srun --partition=rtx-devel --gpus=1 --time=00:20:00 --pty bash
    module load miniforge3 cuda
    conda activate cneg_geal
    python3 preflight.py --repo /scratch/$USER/cneg/grounders/geal

Reports, in order of how likely each is to waste your afternoon:
  1. torch / CUDA / GPU sanity
  2. whether the repo's imports resolve
  3. which config and checkpoint files exist (and which are MISSING)
  4. shard integrity for large .bin/.pth files
  5. whether flash-attn is actually needed

Exit code 0 means nothing fatal was found. It does NOT mean the model runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

OK, WARN, BAD = "  ok  ", " warn ", " FAIL "
_status = {"fail": 0, "warn": 0}


def say(level, msg):
    if level is BAD:
        _status["fail"] += 1
    elif level is WARN:
        _status["warn"] += 1
    print(f"[{level}] {msg}")


def section(t):
    print(f"\n--- {t} " + "-" * max(0, 60 - len(t)))


# ---------------------------------------------------------------- torch
def check_torch():
    section("torch / CUDA")
    try:
        import torch
    except Exception as exc:
        say(BAD, f"import torch failed: {exc}")
        say(WARN, "if you ran `rm -rf site-packages/torch*` that also removed "
                  "torchvision/torchaudio/torchgen -- reinstall all of them")
        return None

    say(OK, f"torch {torch.__version__}")
    say(OK, f"torch built for CUDA {torch.version.cuda}")

    for name in ("torchvision", "torchaudio"):
        spec = importlib.util.find_spec(name)
        if spec is None:
            say(WARN, f"{name} not installed (often a casualty of rm -rf torch*)")
        else:
            say(OK, f"{name} present")

    if not torch.cuda.is_available():
        say(BAD, "torch.cuda.is_available() is False -- are you on a compute "
                 "node with --gpus=1? login nodes have no GPU")
        return torch

    n = torch.cuda.device_count()
    say(OK, f"{n} GPU(s) visible")
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        say(OK, f"  cuda:{i} {p.name}  {p.total_memory/2**30:.0f} GiB  sm_{p.major}{p.minor}")

    try:
        a = torch.randn(512, 512, device="cuda")
        _ = (a @ a).sum().item()
        torch.cuda.synchronize()
        say(OK, "matmul on GPU succeeded")
    except Exception as exc:
        say(BAD, f"GPU matmul failed: {exc}")

    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        say(OK, f"CUDA_HOME={cuda_home}")
    elif shutil.which("nvcc"):
        say(WARN, f"CUDA_HOME unset but nvcc found at {shutil.which('nvcc')}; "
                  "set CUDA_HOME before any from-source CUDA build")
    else:
        say(WARN, "CUDA_HOME unset and no nvcc -- `module load cuda` first if "
                  "you need to compile extensions (PointNet++ ops, "
                  "gaussian-rasterization, flash-attn)")
    return torch


# ---------------------------------------------------------------- env
def check_env():
    section("environment")
    say(OK, f"python {sys.version.split()[0]}  ({sys.executable})")

    hf = os.environ.get("HF_HOME")
    if not hf:
        say(WARN, "HF_HOME unset -- downloads will fill your /home quota. "
                  'export HF_HOME="/scratch/$USER/.cache/huggingface"')
    elif hf.startswith("/home"):
        say(BAD, f"HF_HOME={hf} points at /home -- move it to /scratch")
    else:
        say(OK, f"HF_HOME={hf}")

    for mod in ("numpy", "scipy", "yaml", "transformers", "pandas"):
        spec = importlib.util.find_spec(mod)
        say(OK if spec else WARN, f"{mod}: {'present' if spec else 'missing'}")


def check_flash_attn():
    section("flash-attn (usually optional)")
    if importlib.util.find_spec("flash_attn") is not None:
        say(OK, "flash_attn installed")
        return
    say(WARN, "flash_attn not installed")
    try:
        import torch
        import torch.nn.functional as F
        q = torch.randn(1, 4, 32, 16, device="cuda", dtype=torch.float16)
        with torch.backends.cuda.sdp_kernel(enable_flash=True):
            F.scaled_dot_product_attention(q, q, q)
        say(OK, "torch SDPA works -- pass attn_implementation='sdpa' and skip "
                "the flash-attn build entirely")
    except Exception as exc:
        say(WARN, f"SDPA probe inconclusive ({type(exc).__name__}); "
                  "try attn_implementation='eager'")


# ---------------------------------------------------------------- repo
def check_repo(repo: Path):
    section(f"repo {repo}")
    if not repo.exists():
        say(BAD, "repo path does not exist")
        return
    say(OK, "repo present")

    # config files referenced by code but frequently uncommitted
    cfg_dir = repo / "config"
    if cfg_dir.exists():
        found = sorted(p.name for p in cfg_dir.glob("*.y*ml"))
        say(OK, f"config/: {', '.join(found) if found else '(empty)'}")
        for expected in ("config_seen.yaml", "config_unseen.yaml"):
            if expected not in found:
                say(WARN, f"config/{expected} MISSING -- referenced by LASO's "
                          "eval scripts; this is the likely cause of the open "
                          "'cannot reproduce' issue. Reconstruct it.")

    # weights
    pats = ("*.pth", "*.pt", "*.ckpt", "*.bin", "*.safetensors")
    weights = [p for pat in pats for p in repo.rglob(pat)]
    if not weights:
        say(WARN, "no weight files found under the repo -- checkpoints may "
                  "live elsewhere, or this repo ships none (LASO ships none)")
    for w in sorted(weights)[:20]:
        mb = w.stat().st_size / 2**20
        lvl = BAD if mb < 1 else OK
        say(lvl, f"{w.relative_to(repo)}  {mb:,.1f} MiB"
                 + ("  <-- suspiciously small, likely truncated" if mb < 1 else ""))

    # hardcoded absolute paths from the authors' machines
    hits = []
    for py in list(repo.rglob("*.py"))[:200]:
        try:
            txt = py.read_text(errors="ignore")
        except Exception:
            continue
        for marker in ("/storage_fast/", "/home/", "/data1/", "C:\\"):
            if marker in txt:
                hits.append(f"{py.relative_to(repo)} contains '{marker}'")
                break
    for h in hits[:10]:
        say(WARN, f"hardcoded path: {h}")
    if len(hits) > 10:
        say(WARN, f"...and {len(hits)-10} more files with hardcoded paths")


def check_import(module: str, repo: Path | None):
    section(f"import {module}")
    if repo:
        sys.path.insert(0, str(repo))
    try:
        importlib.import_module(module)
        say(OK, f"import {module} succeeded")
    except Exception as exc:
        say(BAD, f"import {module} failed: {type(exc).__name__}: {exc}")
        say(WARN, "check the package root -- LASO mixes 'from LASO.model...' "
                  "and bare 'from data_utils...', so the correct cwd differs "
                  "between scripts")


def check_shards(path: Path):
    section(f"shard integrity {path}")
    if not path.exists():
        say(WARN, "path does not exist, skipping")
        return
    for p in sorted(path.rglob("*.bin")) + sorted(path.rglob("*.safetensors")):
        mb = p.stat().st_size / 2**20
        say(BAD if mb < 10 else OK, f"{p.name}  {mb:,.1f} MiB")
    say(WARN, "size > 0 does NOT mean complete. Compare against the source "
              "listing; a snapshot_download that crashed mid-flight leaves "
              "truncated files that resume scripts silently skip.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=None)
    ap.add_argument("--import-module", default=None,
                    help="e.g. model.PointRefer")
    ap.add_argument("--weights", type=Path, default=None,
                    help="directory of downloaded shards to size-check")
    args = ap.parse_args()

    check_env()
    torch = check_torch()
    if torch is not None and torch.cuda.is_available():
        check_flash_attn()
    if args.repo:
        check_repo(args.repo)
    if args.import_module:
        check_import(args.import_module, args.repo)
    if args.weights:
        check_shards(args.weights)

    section("summary")
    print(f"failures: {_status['fail']}   warnings: {_status['warn']}")
    if _status["fail"]:
        print("Fix the failures before running anything expensive.")
    return 1 if _status["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
