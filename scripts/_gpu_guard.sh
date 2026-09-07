# shellcheck shell=bash
# Shared GPU preflight. Source this; do not execute it.
#
#   source "$(dirname "${BASH_SOURCE[0]}")/_gpu_guard.sh"
#   require_gpu "re-dumping heatmaps"
#   ... conda activate cneg_laso ...
#   require_torch_cuda cneg_laso
#
# Two checks, because they fail differently:
#   require_gpu        -- nvidia-smi sees a device. Catches the login node, and
#                         is environment-independent so it can run before any
#                         conda env is active.
#   require_torch_cuda -- torch inside THIS env can actually reach it. Catches a
#                         CPU-only torch build or a CUDA/driver mismatch, which
#                         nvidia-smi cannot see.
#
# Set CNEG_SKIP_GPU_CHECK=1 to bypass (e.g. a machine where nvidia-smi is
# absent but the GPU works through another runtime).

# Non-fatal: echoes a one-line problem description, or nothing if a GPU is
# visible. Lets a caller fold the GPU check into its own preflight so ALL
# problems are reported in one pass rather than the GPU short-circuiting the
# path checks -- you want to learn about a wrong path on the login node,
# before spending an allocation.
gpu_status () {
  [ -n "${CNEG_SKIP_GPU_CHECK:-}" ] && return 0
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "no GPU visible -- nvidia-smi is not on PATH"
  elif ! nvidia-smi -L >/dev/null 2>&1; then
    echo "no GPU visible -- nvidia-smi failed to run"
  elif ! nvidia-smi -L 2>/dev/null | grep -q '^GPU'; then
    echo "no GPU visible -- nvidia-smi reports no device"
  fi
}

# The srun/sbatch guidance, printed once by whoever reports the failure.
gpu_advice () {
  if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "  Not inside a SLURM allocation, so this is probably the login node."
    echo "  There the dumper does not error -- it hangs. Request a GPU first:"
    echo
    echo "    srun --gres=gpu:1 --time=1:30:00 --pty bash"
    echo
    echo "  or submit:  sbatch --gres=gpu:1 --time=1:30:00 <script>"
  else
    echo "  In SLURM job ${SLURM_JOB_ID}, but no GPU is visible -- the"
    echo "  allocation probably lacks --gres=gpu:1."
  fi
  echo "  Set CNEG_SKIP_GPU_CHECK=1 to override."
}

require_gpu () {
  local why="${1:-this step}"
  if [ -n "${CNEG_SKIP_GPU_CHECK:-}" ]; then
    echo "note: CNEG_SKIP_GPU_CHECK set -- skipping GPU preflight." >&2
    return 0
  fi
  local problem; problem="$(gpu_status)"
  if [ -n "$problem" ]; then
    {
      echo "ABORT: $why needs a GPU, but $problem."
      echo
      gpu_advice
    } >&2
    exit 1
  fi
  echo "GPU ok: $(nvidia-smi -L 2>/dev/null | head -1)"
}

require_torch_cuda () {
  local env="${1:-current env}"
  [ -n "${CNEG_SKIP_GPU_CHECK:-}" ] && return 0
  local rc=0
  python3 -c "
import sys
try:
    import torch
except ImportError:
    sys.exit(2)
sys.exit(0 if torch.cuda.is_available() else 1)
" || rc=$?
  case "$rc" in
    0) ;;
    2) echo "ABORT: torch is not installed in conda env '$env'." >&2; exit 1 ;;
    *) {
         echo "ABORT: torch.cuda.is_available() is False in conda env '$env'."
         echo "  nvidia-smi sees a device but torch cannot reach it -- usually a"
         echo "  CPU-only torch build or a CUDA/driver version mismatch."
         echo "  Check:  conda activate $env && python3 -c \\"
         echo "          'import torch;print(torch.__version__, torch.version.cuda)'"
       } >&2; exit 1 ;;
  esac
}
