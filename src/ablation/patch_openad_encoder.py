#!/usr/bin/env python3
"""Wire the pluggable text encoder into OpenAD, reversibly.

Run once, from the OpenAD repo root:

    python3 patch_openad_encoder.py --repo $CNEG/grounders/openad
    python3 patch_openad_encoder.py --repo $CNEG/grounders/openad --revert

What it changes in models/openad_pn2.py
---------------------------------------
1. Removes the MODULE-LEVEL `cls_encoder = ClassEncoder()`. That single global
   is instantiated at import and shared by every model in the process, so two
   arms in one session would silently share an encoder. Each model now owns its
   own.

2. Makes the encoder a submodule selected by `args['text_encoder']`, defaulting
   to 'clip' so existing configs and the released checkpoint still work.

3. Adds a trainable Linear(d_enc -> 512) on EVERY arm including CLIP, so the
   only difference between arms is the pretrained encoder.

The original file is saved as models/openad_pn2.py.orig for --revert.

IMPORTANT: adding the projection changes the state_dict, so a checkpoint trained
with this patch will NOT load into the unpatched model and vice versa. Keep the
released checkpoint and the ablation checkpoints in separate directories.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

OLD_ENCODER = '''class ClassEncoder(nn.Module):
    def __init__(self):
        super(ClassEncoder, self).__init__()
        self.device = torch.device('cuda')
        self.clip_model, _ = clip.load("ViT-B/32", device=self.device)
        for param in self.clip_model.parameters():
            param.requires_grad = False
    def forward(self, classes):
        tokens = clip.tokenize(classes).to(self.device)
        text_features = self.clip_model.encode_text(tokens).to(self.device).permute(1, 0).float()
        return text_features

cls_encoder = ClassEncoder()'''

NEW_ENCODER = '''# --- C-NEG encoder ablation -------------------------------------------------
# The original module-level `cls_encoder = ClassEncoder()` was a single global
# shared by every model in the process. Each model now owns its encoder, so two
# arms can coexist in one session without sharing weights or caches.
from text_encoders import TextEncoder      # noqa: E402
# ---------------------------------------------------------------------------'''

OLD_FORWARD = '''        l0_points = l0_points.permute(0, 2, 1).float()
        with torch.no_grad():
            text_features = cls_encoder(affordance)'''

NEW_FORWARD = '''        l0_points = l0_points.permute(0, 2, 1).float()
        # The frozen encoder is inside TextEncoder (no_grad there); the
        # projection is trainable, so no torch.no_grad() wrapper here.
        text_features = self.cls_encoder(affordance)'''

OLD_INIT = '''        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))'''

NEW_INIT = '''        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # C-NEG ablation: encoder chosen by config, default 'clip' so existing
        # configs and the released checkpoint keep working.
        enc_kind = 'clip'
        if isinstance(args, dict):
            enc_kind = args.get('text_encoder', 'clip')
        elif hasattr(args, 'get'):
            enc_kind = args.get('text_encoder', 'clip')
        elif hasattr(args, 'text_encoder'):
            enc_kind = args.text_encoder
        self.cls_encoder = TextEncoder(enc_kind)
        print(f"[OpenAD] text encoder: {enc_kind} "
              f"(dim {self.cls_encoder.enc_dim} -> 512)")'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    target = args.repo / "models" / "openad_pn2.py"
    backup = target.with_suffix(".py.orig")

    if args.revert:
        if not backup.exists():
            raise SystemExit(f"no backup at {backup}")
        shutil.copy2(backup, target)
        print(f"reverted {target} from {backup}")
        return 0

    src = target.read_text()
    if "text_encoders import TextEncoder" in src:
        raise SystemExit("already patched (use --revert first)")

    for name, old in (("ClassEncoder block", OLD_ENCODER),
                      ("forward() text call", OLD_FORWARD),
                      ("__init__ logit_scale", OLD_INIT)):
        if src.count(old) != 1:
            raise SystemExit(f"cannot find a unique {name} "
                             f"({src.count(old)} matches) -- file differs from "
                             "the version this patch was written against")

    if not backup.exists():
        shutil.copy2(target, backup)
        print(f"backup -> {backup}")

    src = src.replace(OLD_ENCODER, NEW_ENCODER)
    src = src.replace(OLD_INIT, NEW_INIT)
    src = src.replace(OLD_FORWARD, NEW_FORWARD)
    target.write_text(src)

    import ast
    ast.parse(src)
    print(f"patched {target}")
    print("\nNext:")
    print("  1. copy text_encoders.py into the repo root")
    print("  2. add  text_encoder='roberta'  to the model dict in a config")
    print("  3. train each arm into its OWN work_dir")
    print("\nNOTE: the projection layer changes the state_dict. Checkpoints from")
    print("this patched model will NOT load into the unpatched one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
