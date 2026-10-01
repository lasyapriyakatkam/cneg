#!/usr/bin/env python3
"""Do ACRONYM grasps land on the LASO point cloud of the same ShapeNet object?

    conda activate cneg_metrics
    pip install h5py            # once
    python3 check_acronym_alignment.py --cls mug --n 3

WHY THIS IS NEEDED
------------------
ACRONYM grasps are defined on ShapeNetSem meshes. LASO point clouds come from
ShapeNetCore and are normalised to a unit sphere. Same model ID does not mean
same frame: the two releases often differ in up-axis and scale.

WHAT IT DOES
------------
1. Takes the successful ACRONYM grasps for a shape and computes each grasp's
   tool-centre point (the point midway between the fingertips).
2. Normalises those points and the LASO cloud the same way: centre, then scale
   so the largest extent is 1.
3. Tries all 48 axis-aligned transforms (6 axis permutations x 8 sign flips)
   and keeps the one with the lowest mean distance from each grasp point to
   its nearest cloud point.
4. Writes a figure per shape so you can see it, not just trust the number.

READING THE RESULT
------------------
A good alignment has a small residual AND a clear winner: the best transform
should be well ahead of the second best. Successful grasps sit ON the object
surface, so after alignment their centres should hug the cloud.

  residual < ~0.05   frames agree up to an axis flip -- usable
  residual > ~0.15   something else differs (scale, non-axis rotation) -- needs
                     proper registration before the grasps mean anything

ASSUMPTION TO VERIFY
--------------------
The Franka Panda TCP offset of 0.1034 m along the gripper z-axis is the value
used across ACRONYM and Contact-GraspNet. If the figures show grasp centres
floating consistently off the surface by the same amount, this offset is the
first thing to check.
"""
import argparse, glob, itertools, os, pickle, re
import numpy as np

TCP_OFFSET = 0.1034   # metres along gripper z, Franka Panda (see docstring)


def load_laso_clouds(cn):
    clouds, cls = {}, {}
    for split in ("train", "val", "test"):
        for kind, target in (("objects", clouds), ("anno", cls)):
            p = f"{cn}/data/LASO_dataset/{kind}_{split}.pkl"
            if not os.path.exists(p):
                continue
            d = pickle.load(open(p, "rb"))
            if kind == "objects":
                target.update({str(k): np.asarray(v, float) for k, v in d.items()})
            else:
                target.update({str(a["shape_id"]): a["class"] for a in d})
    for k, P in clouds.items():
        if P.shape[0] == 3 and P.shape[1] != 3:
            clouds[k] = P.T
    return clouds, cls


def acronym_index(cn):
    idx = {}
    for f in glob.glob(f"{cn}/data/acronym/**/*.h5", recursive=True):
        m = re.match(r"([^_]+)_([0-9a-f]{32})_", os.path.basename(f))
        if m:
            idx.setdefault(m.group(2), f)
    return idx


def grasp_centres(h5path, show_keys=False):
    import h5py
    with h5py.File(h5path, "r") as h:
        if show_keys:
            print("  h5 keys:")
            h.visit(lambda k: print("   ", k))
        T = np.asarray(h["grasps/transforms"])                # (N, 4, 4)
        ok = np.asarray(h["grasps/qualities/flex/object_in_gripper"]).astype(bool)
    T = T[ok]
    tcp_local = np.array([0.0, 0.0, TCP_OFFSET, 1.0])
    return (T @ tcp_local)[:, :3], int(ok.sum()), len(ok)


def normalise(P):
    P = P - P.mean(axis=0)
    return P / np.ptp(P, axis=0).max()


def axis_transforms():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for r, (c, s) in enumerate(zip(perm, signs)):
                M[r, c] = s
            yield M


def nearest_dist(A, B):
    # mean distance from each point in A to its nearest point in B
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    return d.min(axis=1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cn", default=os.environ.get("CNEG"))
    ap.add_argument("--cls", default="mug")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-grasps", type=int, default=400,
                    help="subsample successful grasps for speed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if not args.cn:
        raise SystemExit("set CNEG or pass --cn")
    out = args.out or f"{args.cn}/figs/acronym_align"
    os.makedirs(out, exist_ok=True)

    clouds, cls = load_laso_clouds(args.cn)
    idx = acronym_index(args.cn)
    ids = sorted(s for s in idx if cls.get(s) == args.cls and s in clouds)
    print(f"{args.cls}: {len(ids)} shapes in both datasets, checking {min(args.n, len(ids))}\n")
    if not ids:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    Ms = list(axis_transforms())
    for i, sid in enumerate(ids[: args.n]):
        G, n_ok, n_all = grasp_centres(idx[sid], show_keys=(i == 0))
        if len(G) == 0:
            print(f"{sid}: no successful grasps, skipping\n")
            continue
        if len(G) > args.max_grasps:
            G = G[rng.choice(len(G), args.max_grasps, replace=False)]
        P = normalise(clouds[sid])
        Gn = normalise(G)

        scores = sorted((nearest_dist(Gn @ M.T, P), k) for k, M in enumerate(Ms))
        best, k = scores[0]
        second = scores[1][0]
        Ga = Gn @ Ms[k].T

        verdict = ("USABLE" if best < 0.05 else
                   "CHECK" if best < 0.15 else "NEEDS REGISTRATION")
        print(f"{sid}")
        print(f"  successful grasps : {n_ok} of {n_all}")
        print(f"  best residual     : {best:.4f}   second best: {second:.4f}")
        print(f"  best transform    :\n{Ms[k].astype(int)}")
        print(f"  verdict           : {verdict}\n")

        fig = plt.figure(figsize=(12, 4))
        for j, (elev, azim) in enumerate(((20, -60), (20, 30), (80, -90))):
            ax = fig.add_subplot(1, 3, j + 1, projection="3d")
            ax.scatter(*P.T, s=1, c="#9AA7B2", alpha=0.5)
            ax.scatter(*Ga.T, s=4, c="#C1272D")
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
        fig.suptitle(f"{args.cls} {sid[:8]}   residual {best:.3f}   {verdict}\n"
                     "grey = LASO point cloud, red = aligned ACRONYM grasp centres",
                     fontsize=10)
        path = f"{out}/{args.cls}_{sid[:8]}.png"
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"  figure -> {path}\n")


if __name__ == "__main__":
    main()
