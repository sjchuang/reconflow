#!/usr/bin/env bash
#
# Install the prerequisites for the reconstruction pipeline:
#   1. fetch third-party sources into third_party/
#   2. apply the 3DGRUT patches
#   3. create .venv and install the Python environment into it
#   4. verify the environment and pre-build the CUDA/OptiX tracers
#
# Needs on the host: Python >= 3.11 with venv, a C++ compiler, and the CUDA 13
# toolkit (nvcc). Nothing is installed outside the project directory.
#
# Usage:
#   ./install.sh                     # full install
#   ./install.sh --recreate          # delete .venv and install from scratch
#   ./install.sh --skip-venv         # only refresh third_party/
#   ./install.sh --skip-verify       # skip the GPU verification step

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$REPO_ROOT/.venv"
PYTHON="${PYTHON:-python3}"
TORCH_VERSION="${TORCH_VERSION:-2.11.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.26.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"

RECREATE=0
SKIP_VENV=0
SKIP_VERIFY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --recreate)          RECREATE=1; shift ;;
    --skip-venv)         SKIP_VENV=1; shift ;;
    --skip-verify)       SKIP_VERIFY=1; shift ;;
    -h|--help)           sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *)                   echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

log() { echo -e "\n\033[1;36m==> $*\033[0m"; }
die() { echo "Error: $*" >&2; exit 1; }

command -v "$PYTHON" >/dev/null || die "'$PYTHON' not found. Set PYTHON=<interpreter>."

# ---------------------------------------------------------------------------
# 1. Third-party sources
# ---------------------------------------------------------------------------
log "Fetching third-party sources"

# Third-party sources are git submodules pinned to the revisions this pipeline
# was validated against. Recursive is required: 3DGRUT needs optix-dev and
# tiny-cuda-nn, and src/keyframe.py resolves the SuperPoint/SuperGlue weights
# from third_party/Hierarchical-Localization/third_party/SuperGluePretrainedNetwork.
SUBMODULES=(third_party/3dgrut third_party/Hierarchical-Localization)

if [[ -d "$REPO_ROOT/.git" ]]; then
  git -C "$REPO_ROOT" submodule update --init --recursive "${SUBMODULES[@]}"
else
  echo "  not a git checkout; expecting third_party/ to be populated already" >&2
fi

for module in "${SUBMODULES[@]}"; do
  if [[ ! -e "$REPO_ROOT/$module/.git" ]]; then
    echo "Error: submodule $module is empty." >&2
    echo "Run: git submodule update --init --recursive" >&2
    exit 1
  fi
done

# ---------------------------------------------------------------------------
# 2. 3DGRUT vGPU allocator patch
# ---------------------------------------------------------------------------
# NVIDIA vGPU profiles report cudaDevAttrMemoryPoolsSupported == 0, so every
# cudaMallocAsync fails with cudaErrorNotSupported. 3DGRUT allocates its OptiX
# BVH/GAS/IAS buffers exclusively through the async API, so without this patch
# training dies with a misleading cudaErrorIllegalAddress. The shim probes pool
# support at runtime and is a no-op on hardware that supports pools.
log "Applying 3DGRUT vGPU allocator patch"

"$PYTHON" "$REPO_ROOT/src/vgpu_patch.py" "$REPO_ROOT/third_party/3dgrut"

# ---------------------------------------------------------------------------
# 2b. 3DGRUT PPISP report patch
# ---------------------------------------------------------------------------
# 3DGRUT writes a ppisp_report/ directory after every PPISP run and has no
# config key to turn it off. PPISP is the default here, so switch it off.
log "Applying 3DGRUT PPISP report patch"

"$PYTHON" "$REPO_ROOT/src/ppisp_report_patch.py" "$REPO_ROOT/third_party/3dgrut"

if [[ "$SKIP_VENV" -eq 1 ]]; then
  log "Skipping the Python environment (--skip-venv)"
  exit 0
fi

# ---------------------------------------------------------------------------
# 3. Python environment
# ---------------------------------------------------------------------------
log "Checking host prerequisites"

"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 11))' \
  || die "$("$PYTHON" --version) is too old; 3DGRUT needs Python >= 3.11. Set PYTHON=<interpreter>."
"$PYTHON" -c 'import venv, ensurepip' 2>/dev/null \
  || die "'$PYTHON' lacks the venv module (on Ubuntu: apt install python3-venv)."
command -v g++ >/dev/null || die "g++ not found. The 3DGRUT tracers are compiled on this machine."

# 3DGRUT JIT-compiles its tracers with nvcc against the installed torch, so the
# toolkit has to be the CUDA release the torch wheel was built for.
if [[ -z "${CUDA_HOME:-}" || ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  if command -v nvcc >/dev/null; then
    CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
  elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    CUDA_HOME=/usr/local/cuda
  else
    die "CUDA toolkit not found. Install the CUDA 13 toolkit, or set CUDA_HOME."
  fi
fi
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"

CUDA_RELEASE="$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+')"
TORCH_CUDA="$(basename "$TORCH_INDEX_URL")"
if [[ "cu${CUDA_RELEASE/./}" != "$TORCH_CUDA" ]]; then
  echo "Error: $CUDA_HOME is CUDA $CUDA_RELEASE, but torch would be installed from" >&2
  echo "       $TORCH_INDEX_URL." >&2
  echo "Point CUDA_HOME at a matching toolkit, or set TORCH_INDEX_URL (and, if that" >&2
  echo "index lacks them, TORCH_VERSION / TORCHVISION_VERSION) to match this one." >&2
  exit 1
fi

echo "  python : $("$PYTHON" --version 2>&1)"
echo "  g++    : $(g++ -dumpfullversion)"
echo "  cuda   : $CUDA_RELEASE ($CUDA_HOME)"

if [[ "$RECREATE" -eq 1 && -d "$VENV" ]]; then
  log "Removing $VENV (--recreate)"
  rm -rf "$VENV"
fi

log "Installing the Python environment into $VENV"

[[ -x "$VENV/bin/python3" ]] || "$PYTHON" -m venv "$VENV"

# run.sh reads this back, so the tracers are rebuilt at run time with the same
# toolkit they were built with here.
echo "export CUDA_HOME=\"$CUDA_HOME\"" > "$VENV/reconflow.env"

# slangc and ninja land in the venv's bin/.
export PATH="$VENV/bin:$PATH"
export PIP_DISABLE_PIP_VERSION_CHECK=1

# Hold torch at the CUDA build installed here: without the constraint, any
# later requirement on torch could swap in the default wheel from PyPI.
echo "torch==$TORCH_VERSION" > "$VENV/constraints.txt"
export PIP_CONSTRAINT="$VENV/constraints.txt"

pip install --upgrade pip
pip install "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" \
  --index-url "$TORCH_INDEX_URL"
pip install -r "$REPO_ROOT/requirements.txt"

# ppisp and fused-ssim compile CUDA extensions against the torch installed
# above, which an isolated build environment would not contain.
pip install --no-build-isolation -r "$REPO_ROOT/third_party/3dgrut/requirements_extra.txt"

# 3DGUT compiles its Slang kernels by shelling out to `slangc`. 3DGRUT's own
# installer pins the version and unpacks it into the environment it is given.
UV_PROJECT_ENVIRONMENT="$VENV" bash "$REPO_ROOT/third_party/3dgrut/scripts/install_slangc.sh"

# ---------------------------------------------------------------------------
# 4. Verify + pre-build the CUDA/OptiX tracers
# ---------------------------------------------------------------------------
if [[ "$SKIP_VERIFY" -eq 1 ]]; then
  log "Skipping verification (--skip-verify)"
  log "Done. Run the pipeline with: ./run.sh all --video <path> --project <dir>"
  exit 0
fi

log "Verifying environment"

# Same environment run.sh sets up.
mkdir -p "$REPO_ROOT/.cache/torch_extensions"
export TORCH_EXTENSIONS_DIR="$REPO_ROOT/.cache/torch_extensions"
export PYTHONPATH="$REPO_ROOT/third_party/Hierarchical-Localization:$REPO_ROOT/third_party/3dgrut"

(cd "$REPO_ROOT" && python3 - <<'PY'
import torch, cv2, pycolmap, lightglue, ppisp, fused_ssim, threedgrut, ncore.data
from hloc import extract_features, match_features

print("torch         :", torch.__version__, "| cuda", torch.version.cuda)
print("cuda arch     :", torch.cuda.get_arch_list())
print("cuda available:", torch.cuda.is_available(), "| devices", torch.cuda.device_count())
print("opencv        :", cv2.__version__, "| ffmpeg",
      "FFMPEG:                      YES" in cv2.getBuildInformation())
print("pycolmap      :", pycolmap.__version__)
print("feature conf  :", "superpoint_max" in extract_features.confs)
print("matcher conf  :", "superpoint+lightglue" in match_features.confs)
print("threedgrut / ncore / ppisp / fused-ssim / lightglue: OK")
assert torch.cuda.is_available(), "torch cannot see a CUDA device"
PY
)
echo "slangc        : $(slangc -version 2>&1)"
test -f "$REPO_ROOT/third_party/Hierarchical-Localization/third_party/SuperGluePretrainedNetwork/models/weights/superglue_outdoor.pth" \
  && echo "SuperGlue weights: OK"

log "Pre-building 3DGRUT CUDA/OptiX extensions (first build takes a few minutes)"

(cd "$REPO_ROOT/third_party/3dgrut" && CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python3 -c '
import os
from hydra import compose, initialize_config_dir
with initialize_config_dir(config_dir=os.path.abspath("configs"), version_base=None):
    grt = compose(config_name="apps/colmap_3dgrt.yaml")
    gut = compose(config_name="apps/colmap_3dgut.yaml")
from threedgrt_tracer.setup_3dgrt import setup_3dgrt
from threedgut_tracer.setup_3dgut import setup_3dgut
setup_3dgrt(grt); print("3DGRT tracer: OK")
setup_3dgut(gut); print("3DGUT tracer: OK")
')

log "Done. Run the pipeline with: ./run.sh all --video <path> --project <dir>"
