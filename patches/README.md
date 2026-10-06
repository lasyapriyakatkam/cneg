# Grounder checkouts (live in ~/grounders/, never on scratch)
| repo | url | pinned commit | patch | links (not in patch) |
|---|---|---|---|---|
| LASO | https://github.com/yl3800/LASO.git | c412ec376310fd9d2de0d3ea06516dea50b9d4e8 | laso.patch | config/config_seen.yaml -> ~/cneg-release/configs/laso/config_seen.yaml |
| geal | https://github.com/DylanOrange/geal.git | 3048bb8c859b04b3d7569e2bc186f9880c7109ab | none | ckpt -> ~/cneg_ckpts/geal |

Rebuild: `git clone <url> && git -C <repo> checkout <commit> && git -C <repo> apply ~/cneg-release/patches/<patch>`, then recreate the links.
LASO data path: env `LASO_DATA` (default /scratch/katkam_l_neu/cneg/data/LASO_dataset; archive in ~/datasets/).
OpenAD: not yet moved; still at $CNEG/grounders/openad.
Verified 6 Oct 2026: fresh LASO checkout + laso.patch reproduces pointrefer_v3 heatmaps bit-identically (5 random pairs, 15 arrays, max|Δ| 0).
