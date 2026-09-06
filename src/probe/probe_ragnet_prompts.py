#!/usr/bin/env python3
"""Follow-up probe: is AffordanceVLM's failure to discriminate parts a
capability limit, or a prompt-format / distribution mismatch?

probe_ragnet.py established that "Where is the handle?" and "Where is the
blade?" produce the same mask. Three explanations remain:

  1. The model cannot discriminate parts at all.
  2. The prompt FORMAT is wrong. RAGNet trained on task instructions like
     "Once the hammers are located, hold the handle and hammer in the nails."
     InstructPart's "Where is the X of the Y in this image?" is a different
     register, and LISA-family models are sensitive to phrasing.
  3. The IMAGES are out of distribution. RAGNet trained on HANDAL robot-view
     frames, GraspNet scenes and egocentric video; these are 1500x2000 web
     photographs.

This tests (2) by sweeping prompt registers on the same image. If ANY register
produces different masks for handle vs blade, the model can discriminate and
the earlier result was a phrasing problem.

    python3 probe_ragnet_prompts.py [knife_index]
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
def run(img, text, prefix="You are an embodied robot. "):
    osz = [img.shape[:2]]
    clip = proc.preprocess(img, return_tensors="pt")["pixel_values"][0]
    clip = clip.unsqueeze(0).cuda().bfloat16()
    a = resize.apply_image(img)
    rl = [a.shape[:2]]
    a = sam_prep(torch.from_numpy(a).permute(2, 0, 1).contiguous())
    a = a.unsqueeze(0).cuda().bfloat16()

    conv = conversation_lib.conv_templates["llava_v1"].copy()
    conv.messages = []
    p = DEFAULT_IMAGE_TOKEN + "\n" + prefix + text
    p = p.replace(DEFAULT_IMAGE_TOKEN,
                  DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN)
    conv.append_message(conv.roles[0], p)
    conv.append_message(conv.roles[1], "")
    ids = tokenizer_image_token(conv.get_prompt(), tok, return_tensors="pt")
    ids = ids.unsqueeze(0).cuda()

    out_ids, masks = model.evaluate(clip, a, ids, rl, osz,
                                    max_new_tokens=512, tokenizer=tok)
    txt = tok.decode(out_ids[0][out_ids[0] != -200], skip_special_tokens=False)
    for mk in masks:
        if mk.shape[0]:
            return torch.sigmoid(mk[0].float()).cpu().numpy(), txt.replace("\n", " ")
    return None, txt.replace("\n", " ")


# (register name, handle prompt, blade prompt)
REGISTERS = [
    ("instructpart Q",
     "Where is the handle of the knife in this image?",
     "Where is the blade of the knife in this image?"),
    ("bare noun phrase",
     "handle of the knife",
     "blade of the knife"),
    ("imperative (HANDAL-like)",
     "Hold the handle of the knife to pick it up.",
     "Use the blade of the knife to cut the vegetable."),
    ("segmentation request",
     "Please segment the handle of the knife.",
     "Please segment the blade of the knife."),
    ("task instruction",
     "I want to pick up the knife safely. Which part should I grasp?",
     "I want to cut some bread. Which part of the knife does the cutting?"),
    ("affordance only",
     "the part that can be held",
     "the part that can cut"),
]

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rows = list(csv.DictReader(open(f"{CN}/data/cneg_pairs_instructpart.csv")))
knives = [r for r in rows if r["object"] == "knife"
          and r["pair_type"] == "B_nohint" and r["question_idx"] == "0"]
r = knives[idx]

img = cv2.cvtColor(cv2.imread(f"{ROOT}/{r['image_path']}"), cv2.COLOR_BGR2RGB)
T = cv2.imread(f"{ROOT}/{r['mask_path']}", 0) >= 1
B = cv2.imread(f"{ROOT}/{r['forbidden_mask_path']}", 0) >= 1
print(f"image  : {r['image_path']}  {img.shape}")
print(f"handle {T.mean():.3%}   blade {B.mean():.3%}   union {(T|B).mean():.3%}\n")

print(f"{'register':26s} {'prompt':7s} {'m_handle':>9s} {'m_blade':>9s} "
      f"{'area':>8s}   mask-diff")
print("-" * 78)

for name, qh, qb in REGISTERS:
    hh, _ = run(img, qh)
    hb, _ = run(img, qb)
    if hh is None or hb is None:
        print(f"{name:26s} NO MASK EMITTED")
        continue
    # how different are the two predictions? 0 = identical
    diff = float(np.abs(hh - hb).mean())
    for tag, h in (("handle", hh), ("blade", hb)):
        tot = h.sum()
        print(f"{name:26s} {tag:7s} {h[T].sum()/tot:9.3f} {h[B].sum()/tot:9.3f} "
              f"{(h>0.5).mean():8.3%}" + (f"   {diff:.4f}" if tag == "handle" else ""))
    print()

print("mask-diff is the mean absolute difference between the handle-prompt and")
print("blade-prompt heatmaps. Near 0 means the model ignored the question.")
print("Any register with a clearly non-zero diff AND m_handle > m_blade for the")
print("handle prompt would show the model CAN discriminate, and the earlier")
print("result was a phrasing problem rather than a capability limit.")
