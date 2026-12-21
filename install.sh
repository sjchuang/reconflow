#!/usr/bin/env bash
#
# Install the prerequisites for the reconstruction pipeline:
#   1. fetch third-party sources into third_party/
#   2. apply the 3DGRUT patches
#   3. build the Docker environment image
#   4. verify the image and pre-build the CUDA/OptiX tracers
#
# Usage:
#   ./install.sh                     # full install
#   ./install.sh --no-cache          # rebuild the image from scratch
#   ./install.sh --skip-build        # only refresh third_party/
#   ./install.sh --skip-verify       # skip the GPU verification step

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-reconstruction:cuda13}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:25.04-py3}"
COLMAP_TAG="${COLMAP_TAG:-4.1.1}"
PYCOLMAP_VERSION="${PYCOLMAP_VERSION:-4.1.1}"
BUILD_JOBS="${BUILD_JOBS:-$(nproc)}"

NO_CACHE=""
SKIP_BUILD=0
SKIP_VERIFY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-cache)          NO_CACHE="--no-cache"; shift ;;
    --skip-build)        SKIP_BUILD=1; shift ;;
    --skip-verify)       SKIP_VERIFY=1; shift ;;
    -h|--help)           sed -n '2,13p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *)                   echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

log() { echo -e "\n\033[1;36m==> $*\033[0m"; }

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

python3 "$REPO_ROOT/src/vgpu_patch.py" "$REPO_ROOT/third_party/3dgrut"

# ---------------------------------------------------------------------------
# 2b. 3DGRUT PPISP report patch
# ---------------------------------------------------------------------------
# 3DGRUT writes a ppisp_report/ directory after every PPISP run and has no
# config key to turn it off. PPISP is the default here, so switch it off.
log "Applying 3DGRUT PPISP report patch"

python3 "$REPO_ROOT/src/ppisp_report_patch.py" "$REPO_ROOT/third_party/3dgrut"

# ---------------------------------------------------------------------------
# 3. Docker image
# ---------------------------------------------------------------------------
if [[ "$SKIP_BUILD" -eq 1 ]]; then
  log "Skipping image build (--skip-build)"
else
  log "Building $IMAGE from $BASE_IMAGE"

  # The Dockerfile copies nothing, so the build context is just docker/.
  docker build $NO_CACHE \
    -f "$REPO_ROOT/docker/Dockerfile" \
    -t "$IMAGE" \
    --build-arg BASE_IMAGE="$BASE_IMAGE" \
    --build-arg COLMAP_TAG="$COLMAP_TAG" \
    --build-arg PYCOLMAP_VERSION="$PYCOLMAP_VERSION" \
    --build-arg BUILD_JOBS="$BUILD_JOBS" \
    --build-arg UID="$(id -u)" \
    --build-arg GID="$(id -g)" \
    --build-arg USERNAME="$(id -un)" \
    "$REPO_ROOT/docker"
fi

# ---------------------------------------------------------------------------
# 4. Verify + pre-build the CUDA/OptiX tracers
# ---------------------------------------------------------------------------
if [[ "$SKIP_VERIFY" -eq 1 ]]; then
  log "Skipping verification (--skip-verify)"
  log "Done. Run the pipeline with: ./run.sh all --video <path> --project <dir>"
  exit 0
fi

log "Verifying environment"

mkdir -p "$REPO_ROOT/.cache/home" "$REPO_ROOT/.cache/torch_extensions"

# Identity mount: the project appears at the same absolute path inside the
# container, so every path a user types works unchanged. Matches run.sh.
docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -w "$REPO_ROOT" \
  -e HOME="$REPO_ROOT/.cache/home" \
  -e TORCH_EXTENSIONS_DIR="$REPO_ROOT/.cache/torch_extensions" \
  -e PYTHONPATH="$REPO_ROOT/third_party/Hierarchical-Localization:$REPO_ROOT/third_party/3dgrut" \
  "$IMAGE" bash -lc '
set -e
python3 - <<PY
import torch, cv2, pycolmap, lightglue, ppisp, threedgrut, ncore.data
from hloc import extract_features, match_features

print("torch         :", torch.__version__, "| cuda", torch.version.cuda)
print("cuda arch     :", torch.cuda.get_arch_list())
print("cuda available:", torch.cuda.is_available(), "| devices", torch.cuda.device_count())
print("opencv        :", cv2.__version__, "| ffmpeg",
      "FFMPEG:                      YES" in cv2.getBuildInformation())
print("pycolmap      :", pycolmap.__version__)
print("feature conf  :", "superpoint_max" in extract_features.confs)
print("matcher conf  :", "superpoint+lightglue" in match_features.confs)
print("threedgrut / ncore / ppisp / lightglue: OK")
PY
colmap -h 2>&1 | head -1
test -f third_party/Hierarchical-Localization/third_party/SuperGluePretrainedNetwork/models/weights/superglue_outdoor.pth \
  && echo "SuperGlue weights: OK"
'

log "Pre-building 3DGRUT CUDA/OptiX extensions (first build takes a few minutes)"

docker run --rm --gpus all \
  --user "$(id -u):$(id -g)" \
  -v "$REPO_ROOT:$REPO_ROOT" \
  -w "$REPO_ROOT/third_party/3dgrut" \
  -e HOME="$REPO_ROOT/.cache/home" \
  -e TORCH_EXTENSIONS_DIR="$REPO_ROOT/.cache/torch_extensions" \
  -e PYTHONPATH="$REPO_ROOT/third_party/Hierarchical-Localization:$REPO_ROOT/third_party/3dgrut" \
  -e CUDA_VISIBLE_DEVICES=0 \
  "$IMAGE" python3 -c '
import os
from hydra import compose, initialize_config_dir
with initialize_config_dir(config_dir=os.path.abspath("configs"), version_base=None):
    grt = compose(config_name="apps/colmap_3dgrt.yaml")
    gut = compose(config_name="apps/colmap_3dgut.yaml")
from threedgrt_tracer.setup_3dgrt import setup_3dgrt
from threedgut_tracer.setup_3dgut import setup_3dgut
setup_3dgrt(grt); print("3DGRT tracer: OK")
setup_3dgut(gut); print("3DGUT tracer: OK")
'

log "Done. Run the pipeline with: ./run.sh all --video <path> --project <dir>"
