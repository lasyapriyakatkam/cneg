#!/usr/bin/env python3
"""Diagnostic: does AffordanceVLM discriminate parts, or segment whole objects?

The smoke test reported 72% of mass on a blade covering 0.6% of the image, under
a question asking for the handle. Two explanations fit:

  (a) genuine failure -- the model grounds the blade when asked for the handle
  (b) artefact -- the model segments the WHOLE KNIFE, and because the blade is
      tiny, mass on it looks disproportionate

This measures mass on BOTH masks under four prompts. If "ask HANDLE" lands on
the handle and "ask BLADE" lands on the blade, the model discriminates and (a)
is live. If every prompt yields the same blob, it is (b) and the lift figure is
meaningless.

The `area` column is the tell: a whole-knife mask is ~2.8% of pixels here, a
blade-only mask ~0.6%.

    python3 probe_ragnet.py            # first knife pair
    python3 probe_ragnet.py 3          # the 4th knife pair
"""

import csv
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/scratch/katkam_l_neu/AffordanceNet")
CN = os.environ["CNEG"]
CK = "/scratch/katkam_l_neu/AffordanceNet/ckpts/AffordanceVLM-7B"
ROOT = f"{CN}/data/instructpart/InstructPart"

from transformers import AutoTokenizer, CLIPImageProcessor          # noqa: E402
from model.AffordanceVLM import AffordanceVLMForCausalLM            # noqa: E402
from model.llava import conversation as conversation_lib            # noqa: E402
from model.llava.mm_utils import tokenizer_image_token              # noqa: E402
from model.segment_anything.utils.transforms import ResizeLongestSide  # noqa: E402
from utils.utils import (DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN,
                         DEFAULT_IMAGE_TOKEN)                        # noqa: E402

tok = AutoTokenizer.from_pretrained(CK, model_max_length=512,
                                    padding_side="right", use_fast=False)
tok.pad_token = tok.unk_token
tok.add_tokens("[SEG]")
SEG = tok("[SEG]", add_special_tokens=False).input_ids[0]
tok.add_tokens("[AFF]")
AFF = tok("[AFF]", add_special_tokens=False).input_ids[0]

model = AffordanceVLMForCausalLM.from_pretrained(
    CK, low_cpu_mem_usage=True, vision_tower="openai/clip-vit-large-patch14",
    seg_token_idx=SEG, aff_token_idx=AFF, torch_dtype=torch.bfloat16)
model.get_model().initialize_vision_modules(model.get_model().config)
model.get_model().get_vision_tower().to(dtype=torch.bfloat16)
model = model.bfloat16().cuda().eval()
proc = CLIPImageProcessor.from_pretrained(model.config.vision_tower)
resize = ResizeLongestSide(1024)
print(f"[model] loaded, {torch.cuda.memory_allocated()/2**30:.1f} GiB\n")


def sam_prep(x, size=1024):
    mean = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
    std = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
    x = (x - mean) / std
    h, w = x.shape[-2:]
    return F.pad(x, (0, size - w, 0, size - h))


@torch.no_grad()
def run(img, text):
    osz = [img.shape[:2]]
    clip = proc.preprocess(img, return_tensors="pt")["pixel_values"][0]
    clip = clip.unsqueeze(0).cuda().bfloat16()
    a = resize.apply_image(img)
    rl = [a.shape[:2]]
    a = sam_prep(torch.from_numpy(a).permute(2, 0, 1).contiguous())
    a = a.unsqueeze(0).cuda().bfloat16()

    conv = conversation_lib.conv_templates["llava_v1"].copy()
    conv.messages = []
    p = DEFAULT_IMAGE_TOKEN + "\n" + "You are an embodied robot. " + text
    p = p.replace(DEFAULT_IMAGE_TOKEN,
                  DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN)
    conv.append_message(conv.roles[0], p)
    conv.append_message(conv.roles[1], "")
    ids = tokenizer_image_token(conv.get_prompt(), tok, return_tensors="pt")
    ids = ids.unsqueeze(0).cuda()

    out_ids, masks = model.evaluate(clip, a, ids, rl, osz,
                                    max_new_tokens=512, tokenizer=tok)
    txt = tok.decode(out_ids[0][out_ids[0] != -200], skip_special_tokens=False)
    txt = txt.replace("\n", " ").strip()
    for mk in masks:
        if mk.shape[0]:
            return torch.sigmoid(mk[0].float()).cpu().numpy(), txt
    return None, txt


idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rows = list(csv.DictReader(open(f"{CN}/data/cneg_pairs_instructpart.csv")))
knives = [r for r in rows if r["object"] == "knife"
          and r["pair_type"] == "B_nohint" and r["question_idx"] == "0"]
r = knives[idx]

img = cv2.cvtColor(cv2.imread(f"{ROOT}/{r['image_path']}"), cv2.COLOR_BGR2RGB)
T = cv2.imread(f"{ROOT}/{r['mask_path']}", 0) >= 1
B = cv2.imread(f"{ROOT}/{r['forbidden_mask_path']}", 0) >= 1

print(f"image  : {r['image_path']}  {img.shape}")
print(f"handle : {T.mean():.3%} of pixels")
print(f"blade  : {B.mean():.3%} of pixels")
print(f"union  : {(T | B).mean():.3%}  (a whole-knife mask should look like this)\n")

PROMPTS = [
    ("affirm (no hint)", r["q_aff"]),
    ("negated",          r["q_neg"]),
    ("ask HANDLE",       "Where is the handle of the knife in this image?"),
    ("ask BLADE",        "Where is the blade of the knife in this image?"),
]

for label, q in PROMPTS:
    h, txt = run(img, q)
    if h is None:
        print(f"{label:18s} NO MASK EMITTED   out={txt[:70]}")
        continue
    tot = h.sum()
    mh, mb = h[T].sum() / tot, h[B].sum() / tot
    print(f"{label:18s} handle {mh:6.3f} ({mh/T.mean():6.1f}x)   "
          f"blade {mb:6.3f} ({mb/B.mean():6.1f}x)   "
          f"area>0.5 {(h > 0.5).mean():.3%}")

print("\nRead the area column: ~%.2f%% = whole knife, ~%.2f%% = blade only."
      % ((T | B).mean() * 100, B.mean() * 100))
print("If every prompt gives the same numbers, the model is not discriminating")
print("parts and the lift figure from the smoke test is an artefact.")
