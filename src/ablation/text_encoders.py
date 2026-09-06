"""Pluggable frozen text encoders for the OpenAD encoder ablation.

WHY THIS EXISTS
---------------
The four-arm survey showed that encoder family alone does not predict negation
attraction: OpenAD (frozen CLIP) gives knife dz -0.57, PointRefer (RoBERTa)
-0.31, and GEAL (RoBERTa, different architecture, same LASO data) +0.14 (null).
Encoder and architecture are confounded in every one of those comparisons.

This swaps ONLY the text encoder inside a single architecture, holding the point
encoder, data, loss, optimiser and schedule fixed. It is the controlled test the
survey showed is missing.

THREE THINGS THAT MAKE IT A FAIR COMPARISON
-------------------------------------------
1. **A projection to 512 on every arm, including CLIP.** OpenAD does cosine
   similarity between 512-d point features and text features. CLIP is 512-d,
   RoBERTa/BERT 768-d, MiniLM 384-d. Without a shared trainable
   Linear(d_enc -> 512) you would be comparing "CLIP with no projection" against
   "RoBERTa with one" -- an architecture difference smuggled in as an encoder
   difference. The projection is identical in shape and initialisation across
   arms; only its input width differs.

2. **Mean pooling over the attention mask for the HF encoders.** CLIP's
   encode_text returns one vector per string; RoBERTa/BERT/MiniLM return
   per-token states. Masked mean pooling is applied uniformly to all three, so
   they differ from each other only in pretraining, not in readout.

3. **All encoders frozen.** requires_grad=False everywhere, matching OpenAD's
   original treatment of CLIP. Only the projection and the point encoder train.

CACHING
-------
The affordance vocabulary is 19 fixed strings, re-encoded on all 1006
iterations per epoch. The encoder is frozen so the output is bit-identical every
time. The cache is keyed on the exact string list, so an open-vocabulary
evaluation with different strings recomputes correctly.

Encoders
--------
    clip        CLIP ViT-B/32       512   contrastive, vision-language
    roberta     roberta-base        768   masked LM
    bert        bert-base-uncased   768   masked LM, different corpus
    minilm      all-MiniLM-L6-v2    384   contrastive, TEXT-ONLY

minilm is the interesting cell: it separates "contrastive objective" from
"vision-language grounding". If it patterns with CLIP, the objective is what
matters; if with RoBERTa, vision grounding is.
"""

from __future__ import annotations

import torch
import torch.nn as nn

HF_ENCODERS = {
    "roberta": ("roberta-base", 768),
    "bert": ("bert-base-uncased", 768),
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", 384),
}
CLIP_DIM = 512
PROJ_DIM = 512          # point-feature width OpenAD compares against


class TextEncoder(nn.Module):
    """Frozen text encoder + trainable projection to PROJ_DIM.

    forward(classes) -> [PROJ_DIM, n_classes]

    The transposed layout matches OpenAD's original ClassEncoder, which returns
    .permute(1, 0) so the model can do `point_feats @ text_feats`.
    """

    def __init__(self, kind: str = "clip", proj_dim: int = PROJ_DIM,
                 device: str = "cuda"):
        super().__init__()
        self.kind = kind.lower()
        self.device = torch.device(device)
        self._cache: dict[tuple[str, ...], torch.Tensor] = {}

        if self.kind == "clip":
            import clip
            self.clip_model, _ = clip.load("ViT-B/32", device=self.device)
            self._tokenize = clip.tokenize
            enc_dim = CLIP_DIM
            for p in self.clip_model.parameters():
                p.requires_grad = False
            self.clip_model.eval()
        elif self.kind in HF_ENCODERS:
            from transformers import AutoModel, AutoTokenizer
            name, enc_dim = HF_ENCODERS[self.kind]
            self.tokenizer = AutoTokenizer.from_pretrained(name)
            self.encoder = AutoModel.from_pretrained(name).to(self.device)
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()
        else:
            raise ValueError(f"unknown encoder '{kind}'; "
                             f"choose from clip, {', '.join(HF_ENCODERS)}")

        self.enc_dim = enc_dim
        # Present on EVERY arm, CLIP included -- see docstring point 1.
        self.proj = nn.Linear(enc_dim, proj_dim).to(self.device)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _encode_frozen(self, classes: list[str]) -> torch.Tensor:
        """Raw frozen features, [n_classes, enc_dim]. No grad by construction."""
        if self.kind == "clip":
            tokens = self._tokenize(list(classes)).to(self.device)
            return self.clip_model.encode_text(tokens).float()

        tok = self.tokenizer(list(classes), padding=True, truncation=True,
                             max_length=77, return_tensors="pt").to(self.device)
        out = self.encoder(**tok).last_hidden_state          # [n, T, d]
        # masked mean pool -- identical readout for all HF encoders
        mask = tok["attention_mask"].unsqueeze(-1).float()
        return ((out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).float()

    def forward(self, classes) -> torch.Tensor:
        key = tuple(classes)
        feats = self._cache.get(key)
        if feats is None:
            feats = self._encode_frozen(list(classes))
            self._cache[key] = feats                 # frozen -> safe to cache
        return self.proj(feats).permute(1, 0)        # [proj_dim, n_classes]

    def train(self, mode: bool = True):
        """Keep the frozen encoder in eval mode regardless of model.train()."""
        super().train(mode)
        if self.kind == "clip":
            self.clip_model.eval()
        else:
            self.encoder.eval()
        return self
