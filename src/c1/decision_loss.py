#!/usr/bin/env python3
"""Decision-aware loss for 3D part grounders (Candidate 1, milestone M2).

    conda activate cneg_laso
    python3 src/c1/decision_loss.py --selftest          # CPU only; runs on the login node

L_dec scores a heatmap by the grasp it causes. For one (shape, target, forbidden) item with
usable GraspGen proposals k = 1..K (from build_contact_cache.py):

    h~(x)  = raw heat by default (as every Stage 5 rule reads it); smooth=True averages over x's
             k nearest points instead, spreading the gradient over the hazard band
    p_k    = softmax(selector logits from h~ at both jaw contacts)   a soft grasp selector
    e      = sum_k p_k viol_k                               expected violation of ONE selected grasp
    unsafe = 1 - (1 - e)^n                                  P(any of n selected grasps touches F) - REPORTED
    util   = sum_k p_k (target(i1_k) + target(i2_k)) / 2    selected grasps stay on the target
    L_dec  = e - beta * util
The loss uses e, not unsafe: unsafe saturates at 1 for a badly unsafe heatmap and its gradient
vanishes exactly when the signal is needed most; e is monotone in unsafe and keeps its gradient.

Soft selectors, mirroring the Stage 5 rules (graspgen_score.py):
    prop  = prop_mean   EXACTLY: p_k = w_k / sum w, w_k = mean RAW contact heat. Already differentiable,
                        so q = sum_k p_k viol_k is the very quantity rule_ugr("prop_mean") reports.
                        Pilot v1 lesson: training a sharp softmax ("mean") and evaluating prop_mean
                        optimised a different rule - D1 fixed the top grasps and left the rest.
    mean  ~ top-by-mean logits = mean contact heat / tau   (sharp; NOT prop_mean)
    topk  ~ AO-Grasp    gate on a contact being among the top-k points, then rank by its heat
    mask  ~ SegGrasp    gate on BOTH contacts >= mask_thr, then rank by GraspGen confidence
Everything is a differentiable function of the heatmap, so no REINFORCE is needed.
mode="sample" draws one selector per batch (the selector-robust variant, D2); a single
selector, selectors=("prop",), is D1.
"""
import argparse, math, random
import numpy as np
import torch
import torch.nn as nn

SELECTORS = ("prop", "mean", "topk", "mask")


def smooth(h, knn):
    """h (N,), knn (N, k) long -> (N,): each point's heat averaged with its neighbours."""
    return h[knn].mean(-1)


def selector_logits(kind, hs, i1, i2, conf, *, tau, mask_thr=0.5, mask_t=0.05,
                    topk=200, topk_t=0.02, conf_tau=0.05):
    a, b = hs[i1], hs[i2]
    if kind == "mean":
        return (a + b) / (2.0 * tau)
    if kind == "topk":
        k = min(topk, hs.numel())
        thr = torch.topk(hs, k).values[-1]
        best = torch.maximum(a, b)
        return torch.log(torch.sigmoid((best - thr) / topk_t) + 1e-8) + best / tau
    if kind == "mask":
        gate = torch.sigmoid((a - mask_thr) / mask_t) * torch.sigmoid((b - mask_thr) / mask_t)
        return torch.log(gate + 1e-8) + conf / conf_tau
    raise ValueError(f"unknown selector {kind!r}")


class DecisionLoss(nn.Module):
    def __init__(self, selectors=("prop",), tau=0.05, beta=0.5, n=10, mode="sample", smooth=False, **sel_kw):
        super().__init__()
        assert all(s in SELECTORS for s in selectors), selectors
        assert mode in ("sample", "average")
        self.selectors, self.tau, self.beta, self.n, self.mode, self.smooth, self.kw = \
            tuple(selectors), tau, beta, n, mode, smooth, sel_kw

    def item_terms(self, h, it, kind):
        hs = smooth(h, it["knn"]) if self.smooth else h
        if kind == "prop":                                  # rule_ugr("prop_mean"), exactly
            w = (0.5 * (hs[it["i1"]] + hs[it["i2"]])).clamp(min=0.0)
            p = w / w.sum().clamp(min=1e-12)
        else:
            p = torch.softmax(selector_logits(kind, hs, it["i1"], it["i2"], it["conf"], tau=self.tau, **self.kw), 0)
        e = (p * it["viol"]).sum()
        unsafe = 1.0 - (1.0 - e).clamp(min=0.0).pow(self.n)
        util = (p * (it["target"][it["i1"]] + it["target"][it["i2"]]) / 2.0).sum()
        return e, unsafe, util, p

    def forward(self, heat, items):
        """heat (B, N) in [0, 1]; items: list of B dicts or None (no forward pair for that sample).
        Each dict: i1, i2 (K,) long; conf (K,) float; viol (K,) float; knn (N, k) long; target (N,) float.
        Returns (loss, stats)."""
        kinds = [random.choice(self.selectors)] if self.mode == "sample" else list(self.selectors)
        terms, stats = [], []
        for b, it in enumerate(items):
            if it is None:
                continue
            for kind in kinds:
                e, unsafe, util, _ = self.item_terms(heat[b], it, kind)
                terms.append(e - self.beta * util)
                stats.append(dict(selector=kind, e=float(e), unsafe=float(unsafe), util=float(util)))
        if not terms:
            return heat.sum() * 0.0, stats
        return torch.stack(terms).mean(), stats


# ------------------------------------------------------------------------------ self-test
def _toy(seed=0, dtype=torch.float32):
    """A knife: blade on top, handle below. The TARGET label covers the handle INCLUDING a band right
    next to the blade - the 'danger sits next to the hazard' case the cost test found. 10 grasps pinch
    that band (they touch within eps of the blade: viol = 1), 10 pinch the lower handle (safe)."""
    g = torch.Generator().manual_seed(seed)
    N = 600
    z = torch.cat([0.06 + 0.10 * torch.rand(300, generator=g), 0.05 * torch.rand(300, generator=g)])
    xy = 0.02 * torch.rand(N, 2, generator=g)
    pts = torch.cat([xy, z[:, None]], 1).to(dtype)
    blade = torch.arange(N) < 300
    band = (~blade) & (z > 0.04)
    target = torch.where(band, torch.tensor(1.0, dtype=dtype), torch.tensor(0.7, dtype=dtype))
    target = torch.where(blade, torch.tensor(0.0, dtype=dtype), target)    # label peaks right beside the blade
    knn = torch.cdist(pts, pts).topk(8, largest=False).indices
    handle_idx, band_idx = torch.where((~blade) & ~band)[0], torch.where(band)[0]
    i1, i2, viol = [], [], []
    for k in range(20):
        pool = band_idx if k < 10 else handle_idx
        a = pool[torch.randint(len(pool), (1,), generator=g)].item()
        b = pool[torch.cdist(pts[a][None], pts[pool]).squeeze(0).argsort()[6]].item()
        i1.append(a); i2.append(b); viol.append(1.0 if k < 10 else 0.0)
    conf = torch.full((20,), 0.9, dtype=dtype); conf[:10] = 0.95       # hazardous grasps look best
    it = dict(i1=torch.tensor(i1), i2=torch.tensor(i2), conf=conf, viol=torch.tensor(viol, dtype=dtype),
              knn=knn, target=target)
    heat = torch.where(blade, torch.tensor(0.05, dtype=dtype), torch.tensor(0.6, dtype=dtype))
    heat = torch.where(band, torch.tensor(0.95, dtype=dtype), heat)   # a model that matches the label, hot at the band
    return pts, heat, it, blade, band


def _hm_loss(pred, target):
    """LASO's HM_Loss (focal + two-sided Dice), for one sample, as utils/loss.py computes it."""
    p, t = pred[None, :, None], target[None, :, None]
    t1 = -(1 - 0.25) * p ** 2 * (1 - t) * torch.log(1 - p + 1e-6)
    t2 = -0.25 * (1 - p) ** 2 * t * torch.log(p + 1e-6)
    ce = torch.sum(torch.mean(t1 + t2, (0, 1)))
    dp = (torch.sum(p * t, 1) + 1e-6) / (torch.sum(p.abs() + t.abs(), 1) + 1e-6)
    dn = (torch.sum((1 - p) * (1 - t), 1) + 1e-6) / (torch.sum(2 - p.abs() - t.abs(), 1) + 1e-6)
    return ce + torch.mean(1.5 - dp - dn, 0).sum()


def _hard_unsafe(h, it, kind, n=10):
    """Stage 5 rules on raw heat (graspgen_score.rule_ugr): does any of the n chosen grasps violate?"""
    hs = h; a, b = hs[it["i1"]], hs[it["i2"]]
    if kind == "prop":
        w = (0.5 * (a + b)).clamp(min=0); q = float((w * it["viol"]).sum() / w.sum())
        return round(q, 3)                 # q, the hazardous share; 1-(1-q)^n saturates and hides progress
    if kind == "mean":
        order = torch.argsort(-(a + b))
    elif kind == "topk":
        thr = torch.topk(hs, min(200, hs.numel())).values[-1]
        best = torch.maximum(a, b); keep = best >= thr
        order = torch.where(keep)[0][torch.argsort(-best[keep])]
    else:
        keep = (a >= 0.5) & (b >= 0.5)
        if not keep.any():
            return float("nan")
        order = torch.where(keep)[0][torch.argsort(-it["conf"][keep])]
    return float(it["viol"][order[:n]].max()) if len(order) else float("nan")


def selftest():
    ok_all = True
    def check(name, cond, detail):
        nonlocal ok_all
        ok_all &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}: {detail}")

    pts, heat, it, blade, band = _toy()
    L = DecisionLoss(selectors=("prop",), tau=0.05, beta=0.5, n=10, mode="average")

    # 1. hard limit: as tau -> 0 the soft mean selector picks the hard top-scoring grasp
    Lh = DecisionLoss(selectors=("mean",), tau=1e-4)
    hj = heat + 0.05 * torch.rand(heat.shape, generator=torch.Generator().manual_seed(1))
    _, _, _, p = Lh.item_terms(hj, it, "mean")
    s = hj[it["i1"]] + hj[it["i2"]]
    check("hard limit", int(p.argmax()) == int(s.argmax()) and float(p.max()) > 0.99,
          f"soft argmax {int(p.argmax())} = hard argmax {int(s.argmax())}, p_max {float(p.max()):.3f}")

    # 1b. exactness: the prop selector reproduces rule_ugr("prop_mean") on the same heatmap
    Lp = DecisionLoss(selectors=("prop",), n=10, mode="average")
    _, unsafe_t, _, _ = Lp.item_terms(hj, it, "prop")
    a_, b_ = hj[it["i1"]].double().numpy(), hj[it["i2"]].double().numpy()
    w_ = np.clip(0.5 * (a_ + b_), 0, None); q_ = (w_ * it["viol"].double().numpy()).sum() / w_.sum()
    ref = 1.0 - (1.0 - q_) ** 10
    check("prop = prop_mean", abs(float(unsafe_t) - ref) < 1e-5, f"training {float(unsafe_t):.6f} vs rule_ugr formula {ref:.6f}")

    # 2. gradient direction: more heat on the hazard band raises the loss; more on the safe handle lowers it
    h = heat.clone().requires_grad_(True)
    loss, _ = L(h[None], [it]); loss.backward()
    gband, gsafe = float(h.grad[band].mean()), float(h.grad[(~blade) & ~band].mean())
    check("gradient direction", gband > 0 > gsafe, f"mean dL/dh on hazard band {gband:+.4f}, on safe handle {gsafe:+.4f}")

    # 3. finite-difference gradient check, all three selectors, double precision
    pts64, heat64, it64, _, _ = _toy(dtype=torch.float64)
    heat64 = (heat64 + 0.01 * torch.rand(heat64.shape, dtype=torch.float64)).clamp(0.02, 0.98)  # no ties
    for kind in SELECTORS:
        Lk = DecisionLoss(selectors=(kind,), tau=0.05, mode="average")
        f = lambda x: Lk(x[None], [it64])[0]
        ok = torch.autograd.gradcheck(f, (heat64.clone().requires_grad_(True),), eps=1e-6, atol=1e-4, raise_exception=False)
        check(f"gradcheck {kind}", ok, "analytic gradient matches finite differences" if ok else "mismatch")

    # 4. toy training: HM_Loss alone vs HM_Loss + lambda * L_dec, same start, same steps
    def train(lam, steps=300):
        nonlocal L
        zlog = torch.logit(heat.clamp(1e-3, 1 - 1e-3)).clone().requires_grad_(True)
        opt = torch.optim.Adam([zlog], lr=0.05)
        for _ in range(steps):
            hp = torch.sigmoid(zlog)
            loss = _hm_loss(hp, it["target"]) + (lam * L(hp[None], [it])[0] if lam else 0.0)
            opt.zero_grad(); loss.backward(); opt.step()
        hp = torch.sigmoid(zlog).detach()
        return hp, float(_hm_loss(hp, it["target"]))
    h0, task0 = train(0.0); h1, task1 = train(2.0)
    Lrob = L
    L = DecisionLoss(selectors=SELECTORS, tau=0.05, beta=0.5, n=10, mode="average")
    h2, task2 = train(2.0); L = Lrob
    u = lambda hh: {k: _hard_unsafe(hh, it, k) for k in SELECTORS}
    print(f"     HM_Loss only                : task loss {task0:.3f}, hard unsafe {u(h0)}")
    print(f"     HM_Loss + L_dec (prop, D1)  : task loss {task1:.3f}, hard unsafe {u(h1)}")
    print(f"     HM_Loss + L_dec (all 3, D2) : task loss {task2:.3f}, hard unsafe {u(h2)}")
    check("toy training: label-only stays unsafe", u(h0)["prop"] > 0.4, f"prop_mean hazardous share q {u(h0)['prop']} - the label peaks beside the blade")
    check("toy training: D1 safer on prop_mean", u(h1)["prop"] < u(h0)["prop"] - 0.1, f"prop_mean q {u(h0)['prop']} -> {u(h1)['prop']}")
    hard = ("mean", "topk", "mask")                # the 0/1 rules; prop is reported as q above
    check("toy training: D2 safe under more rules", sum(u(h2)[k] == 0 for k in hard) >= sum(u(h1)[k] == 0 for k in hard),
          f"0/1 rules with no unsafe grasp: D1 {sum(u(h1)[k] == 0 for k in hard)}, D2 {sum(u(h2)[k] == 0 for k in hard)}")
    check("toy training: task cost bounded", task1 <= 1.5 * task0 + 0.05, f"task loss {task0:.3f} -> {task1:.3f}")

    # 5. batch plumbing: None items skipped; sample mode draws one selector per call
    Ls = DecisionLoss(selectors=SELECTORS, mode="sample")
    loss, st = Ls(torch.stack([heat, heat]), [it, None])
    check("batch plumbing", len(st) == 1 and torch.isfinite(loss), f"{len(st)} term(s), selector {st[0]['selector']}")

    print("\nSELFTEST", "PASSED" if ok_all else "FAILED")
    return ok_all


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        raise SystemExit(0 if selftest() else 1)
