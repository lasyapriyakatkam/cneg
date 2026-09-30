#!/usr/bin/env bash
# GraspGen setup for AICR (Blackwell, sm_120), in stages. Run one at a time:
#
#   bash setup_graspgen.sh inspect   # login node -- shows pins BEFORE installing
#   bash setup_graspgen.sh env       # login node -- env cloned from cneg_laso
#   bash setup_graspgen.sh models    # login node -- checkpoints (needs internet)
#   bash setup_graspgen.sh build     # GPU node   -- compiles pointnet2_ops
#   bash setup_graspgen.sh test      # GPU node   -- import + CUDA checks
#
# VERIFIED from the README: repo NVlabs/GraspGen; checkpoints at Hugging Face
# adithyamurali/GraspGenModels; install is `uv pip install -e .` plus
# ./install_uv_pointnet.sh; Python 3.10; Franka Panda and Robotiq 2F-140.
#
# ESTABLISHED BY `inspect` (Sep 2026):
#   - pyproject pins torch==2.1.0 / torchvision==0.16.0 (pre-Blackwell)
#   - PyG deps (torch-cluster/-scatter/-geometric) come from the torch-2.1.0+cu121
#     wheel index -- wrong for torch 2.8, so they are installed from the 2.8 index
#   - spconv-cu120 -- unlikely to carry sm_120 kernels; installed and tested
#     separately (shared blocker with Find3D)
#   - install_uv_pointnet.sh HARDCODES TORCH_CUDA_ARCH_LIST="8.6" inside itself,
#     overriding anything exported beforehand. `build` bypasses it and runs the
#     one line it wraps with 12.0.
#   - install test: python tests/test_inference_installation.py
#
# NOT VERIFIED, and why the stages exist:
#   - GraspGen's torch pin predates sm_120, so `env` builds a FRESH Python 3.10
#     env with torch 2.8.0+cu128 (the build proven on these nodes) and installs
#     GraspGen with --no-deps, then its other deps without torch.
#     (An earlier version cloned cneg_laso -- but that env is Python 3.9, and
#     GraspGen requires >=3.10. `env` removes that broken clone if it finds it.)
#   - install_uv_pointnet.sh's contents. `build` runs it with `uv pip` replaced by
#     `pip`, inside the conda env. Check `inspect`'s output confirms that is sane.
#   - the Franka checkpoint's filename. `models` lists what is actually there.
set -euo pipefail

CNEG=${CNEG:-/scratch/katkam_l_neu/cneg}
export HF_HOME=${HF_HOME:-/scratch/katkam_l_neu/.cache/huggingface}
export PYTHONNOUSERSITE=1
SRC="$CNEG/GraspGen"
MODELS="$CNEG/models/GraspGenModels"
ENV=graspgen

# conda's activate.d scripts (cuda-nvcc's references NVCC_PREPEND_FLAGS unguarded)
# are not safe under `set -u`, so relax it only while conda activates.
activate() {
  set +u
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$ENV"
  set -u
}

stage=${1:-}
case "$stage" in

inspect)
  [ -d "$SRC" ] || git clone https://github.com/NVlabs/GraspGen.git "$SRC"
  cd "$SRC"
  echo "=== pyproject: python + torch-family pins ==="
  grep -n -i -E "python|torch|cuda|numpy|spconv|pointnet" pyproject.toml || true
  echo; echo "=== install_uv_pointnet.sh ==="
  cat install_uv_pointnet.sh 2>/dev/null || echo "(not found -- look for another pointnet installer)"
  echo; echo "=== README: installation-test lines ==="
  grep -n -i -E -A3 "check if installation|installation has succeeded|pytest|test_" README.md | head -40 || true
  echo; echo "Paste all of the above before running 'env'."
  ;;

env)
  set +u; source "$(conda info --base)/etc/profile.d/conda.sh"; set -u
  if conda env list | grep -q "^$ENV "; then
    OK=$(conda run -n "$ENV" python -c "import sys;print(sys.version_info >= (3,10))")
    if [ "$OK" != "True" ]; then
      echo "removing existing '$ENV' env: Python < 3.10 (the old cneg_laso clone)"
      conda env remove -n "$ENV" -y
    fi
  fi
  if ! conda env list | grep -q "^$ENV "; then
    conda create -n "$ENV" python=3.10 -y
    activate
    pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
  else
    activate
  fi
  python -c "import sys,torch;print('python',sys.version.split()[0],'torch',torch.__version__)"
  BEFORE=$(python -c "import torch;print(torch.__version__)")
  cd "$SRC"
  pip install -e . --no-deps
  # everything GraspGen declares EXCEPT the torch family, which stays as cloned
  # tomllib is 3.11+; on 3.10 use tomli. NO regex fallback: a non-greedy match
  # stops at the first "]", which "scene-synthesizer[recommend]" contains, and
  # silently dropped every dependency after it.
  pip install -q tomli
  python - <<'PY' > /tmp/graspgen_deps.txt
import re, sys
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
deps = tomllib.loads(open("pyproject.toml").read()).get("project", {}).get("dependencies", [])
# exact torch-family names, plus the PyG and spconv builds tied to torch 2.1 --
# those are installed against torch 2.8 in `build`. Other torch-* packages survive.
LATER = {"torch-cluster", "torch-scatter", "torch-sparse", "torch-geometric"}
def name(d): return re.split(r"[<>=!~;\[ ]", d.strip(), 1)[0].lower().replace("_", "-")
keep = [d for d in deps
        if not re.match(r"\s*(torch|torchvision|torchaudio)\s*([<>=!~;\[]|$)", d, re.I)
        and name(d) not in LATER and not name(d).startswith("spconv")]
print("\n".join(keep))
PY
  echo "installing $(wc -l < /tmp/graspgen_deps.txt) declared deps (torch, PyG, spconv deferred to build)"
  pip install -r /tmp/graspgen_deps.txt
  AFTER=$(python -c "import torch;print(torch.__version__)")
  echo "torch before: $BEFORE   after: $AFTER"
  [ "$BEFORE" = "$AFTER" ] || { echo "!! torch changed -- a dependency pulled it. Stop and report."; exit 1; }
  echo; echo "=== does GraspGen's own code import spconv? ==="
  grep -rln "import spconv\|from spconv" "$SRC" --include=*.py | grep -v "/tests/" || echo "(no spconv import found)"
  ;;

models)
  mkdir -p "$MODELS"
  python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("adithyamurali/GraspGenModels", local_dir="$MODELS")
PY
  echo "=== gripper configs available ==="
  find "$MODELS" -name "*.yml" | sort
  ;;

build)
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name --format=csv,noheader \
    || { echo "!! no GPU -- run 'build' inside srun"; exit 1; }
  # set before activation: cuda-nvcc's activate script may build -ccbin from CXX
  export CC=/usr/bin/g++ CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++
  activate
  command -v nvcc >/dev/null || { echo "!! no nvcc -- try 'module load cuda', or"
    echo "   conda install -n $ENV -c nvidia cuda-nvcc=12.8 -y   then rerun build"; exit 1; }
  echo "nvcc: $(nvcc --version | tail -1)"
  export TORCH_CUDA_ARCH_LIST="12.0"            # Blackwell -- NOT the script's 8.6
  TV=$(python -c "import torch;print(torch.__version__.split('+')[0])")
  echo "=== PyG against torch $TV ==="
  pip install torch-scatter torch-cluster -f "https://data.pyg.org/whl/torch-${TV}+cu128.html"
  pip install torch-geometric
  echo "=== pointnet2_ops for sm_120 (bypassing install_uv_pointnet.sh) ==="
  cd "$SRC/pointnet2_ops" && pip install --no-build-isolation .
  echo "=== spconv (same wheel Find3D tries) ==="
  pip install spconv-cu126
  ;;

test)
  activate
  python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
x = torch.randn(4, 3, device="cuda"); print("cuda tensor ok", tuple(x.shape))
for mod in ("pointnet2_ops", "grasp_gen"):
    try:
        __import__(mod); print("import ok  ", mod)
    except Exception as e:
        print("import FAIL", mod, "--", type(e).__name__, e)
PY
  python - <<'PY'
import torch
try:
    import spconv.pytorch as sp
    g = torch.stack(torch.meshgrid(*[torch.arange(4)]*3, indexing="ij"), -1).reshape(-1, 3)
    c = torch.cat([torch.zeros(len(g), 1, dtype=torch.long), g], 1).int().cuda()
    t = sp.SparseConvTensor(torch.randn(len(g), 4, device="cuda"), c, [4, 4, 4], 1)
    print("spconv ok  ", tuple(sp.SubMConv3d(4, 8, 3, indice_key="k").cuda()(t).features.shape))
except Exception as e:
    print("spconv FAIL --", type(e).__name__, e)
PY
  echo; echo "=== README installation test ==="
  cd "$SRC" && python tests/test_inference_installation.py
  ;;

*)
  echo "usage: bash setup_graspgen.sh {inspect|env|models|build|test}"; exit 1 ;;
esac
