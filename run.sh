#!/usr/bin/env bash
#
# Run the reconstruction pipeline, whole or one stage at a time.
# Every stage executes inside the Docker environment built by ./install.sh.
#
# Stages:
#   keyframe   video            -> <output>/images/
#   sfm        <output>/images/ -> <output>/sfm/undistorted/
#   render     <output>/sfm/undistorted -> <output>/render/
#   all        keyframe + sfm + render (skips keyframe when --images is given)

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${IMAGE:-reconstruction:cuda13}"

usage() {
  cat << 'EOF'
Usage:
  ./run.sh <stage> [options]

Stages:
  all         Run keyframe -> sfm -> render.
  keyframe    Extract key frames from a video (SuperPoint + SuperGlue).
  sfm         HLoc + COLMAP sparse reconstruction, poses and undistortion.
  render      3DGRUT training and USD export.

Options:
  -v, --video PATH     Input video. Required by 'keyframe', and by 'all'
                       unless --images is given.
  -i, --images PATH    Existing image directory. Skips key frame extraction.
  -o, --output PATH    Output project directory. Required.
  -c, --config PATH    Config file (default: ./config.yaml).
  -g, --gpu ID         GPU index to use (default: 0).
  -a, --algorithm A    Render algorithm: 3dgut | 3dgrt | artifixer.
                       Overrides render.algorithm in the config.
  -m, --mode M         Render mode: continue | replace.
                       Overrides render.mode in the config.
      --shell          Open an interactive shell in the environment instead.
  -h, --help           Show this message.

Layout produced under --output:
  images/              key frames (keyframe stage, or a copy of --images)
  sfm/                 HLoc workspace; sfm/undistorted is the COLMAP dataset
  render/              3DGRUT checkpoints, renders and exported USD

Examples:
  ./run.sh all      --video data/clip.mp4 --output runs/clip
  ./run.sh all      --images data/frames  --output runs/frames
  ./run.sh keyframe --video data/clip.mp4 --output runs/clip
  ./run.sh sfm      --output runs/clip
  ./run.sh render   --output runs/clip
  ./run.sh render   --output runs/clip --algorithm artifixer --mode continue
EOF
  exit "${1:-1}"
}

[[ $# -eq 0 ]] && usage 1

STAGE="$1"; shift
case "$STAGE" in
  all|keyframe|sfm|render) ;;
  -h|--help) usage 0 ;;
  *) echo "Error: unknown stage '$STAGE'." >&2; usage 1 ;;
esac

VIDEO=""
IMAGES=""
OUTPUT=""
CONFIG="$REPO_ROOT/config.yaml"
GPU="0"
ALGORITHM=""
MODE=""
SHELL_MODE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -v|--video)   VIDEO="$2"; shift 2 ;;
    -i|--images)  IMAGES="$2"; shift 2 ;;
    -o|--output)  OUTPUT="$2"; shift 2 ;;
    -c|--config)  CONFIG="$2"; shift 2 ;;
    -g|--gpu)     GPU="$2"; shift 2 ;;
    -a|--algorithm) ALGORITHM="$2"; shift 2 ;;
    -m|--mode)      MODE="$2"; shift 2 ;;
    --shell)      SHELL_MODE=1; shift ;;
    -h|--help)    usage 0 ;;
    *) echo "Error: unknown argument '$1'." >&2; usage 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "Error: image '$IMAGE' not found. Run ./install.sh first." >&2
  exit 1
fi

if [[ -z "$OUTPUT" && "$SHELL_MODE" -eq 0 ]]; then
  echo "Error: --output is required." >&2
  usage 1
fi

if [[ -n "$VIDEO" && -n "$IMAGES" ]]; then
  echo "Error: --video and --images are mutually exclusive." >&2
  exit 1
fi

if [[ -n "$VIDEO" && ! -f "$VIDEO" ]]; then
  echo "Error: video '$VIDEO' not found." >&2
  exit 1
fi

if [[ -n "$IMAGES" && ! -d "$IMAGES" ]]; then
  echo "Error: image directory '$IMAGES' not found." >&2
  exit 1
fi

if [[ ! -f "$CONFIG" ]]; then
  echo "Error: config '$CONFIG' not found." >&2
  exit 1
fi

case "$STAGE" in
  keyframe)
    [[ -z "$VIDEO" ]] && { echo "Error: 'keyframe' requires --video." >&2; exit 1; } ;;
  all)
    [[ -z "$VIDEO" && -z "$IMAGES" ]] && \
      { echo "Error: 'all' requires --video or --images." >&2; exit 1; } ;;
esac

[[ -n "$VIDEO"  ]] && VIDEO="$(realpath "$VIDEO")"
[[ -n "$IMAGES" ]] && IMAGES="$(realpath "$IMAGES")"
CONFIG="$(realpath "$CONFIG")"
if [[ -n "$OUTPUT" ]]; then
  mkdir -p "$OUTPUT"
  OUTPUT="$(realpath "$OUTPUT")"
fi

# ---------------------------------------------------------------------------
# Container invocation
# ---------------------------------------------------------------------------
# Identity mounts: every host path appears at the same absolute path inside
# the container, so paths behave exactly as they do on the host. Inputs living
# outside the project get their own mount.
mkdir -p "$REPO_ROOT/.cache/home" "$REPO_ROOT/.cache/torch_extensions"

MOUNTS=(-v "$REPO_ROOT:$REPO_ROOT")
add_mount() {
  local path="$1" mode="$2"
  [[ -z "$path" ]] && return 0
  # Skip anything already covered by the project mount.
  [[ "$path" == "$REPO_ROOT"/* || "$path" == "$REPO_ROOT" ]] && return 0
  local dir="$path"
  [[ -f "$path" ]] && dir="$(dirname "$path")"
  for existing in "${MOUNTS[@]}"; do
    [[ "$existing" == "$dir:$dir"* ]] && return 0
  done
  MOUNTS+=(-v "$dir:$dir:$mode")
}

# Output first: if an input happens to share a directory with the output, the
# read-write mount must win (add_mount keeps whichever was registered first).
# The config is not mounted at all — it is parsed on the host and passed to the
# stages as explicit flags.
add_mount "$OUTPUT" rw
add_mount "$VIDEO" ro
add_mount "$IMAGES" ro

# ArtiFixer pulls large base models (Wan2.1, Qwen3-VL, MoGe). They live in the
# project at .cache/huggingface.
#
# Deliberately NOT honouring an ambient HF_HOME: this machine exports
# HF_HOME=/data/hf_cache globally, which would silently bypass the in-project
# cache and send downloads to a directory whose .locks/ is root-owned, failing
# with EACCES. Override with RECON_HF_HOME when you actually mean to.
HF_HOME_HOST="${RECON_HF_HOME:-$REPO_ROOT/.cache/huggingface}"
mkdir -p "$HF_HOME_HOST"
HF_HOME_HOST="$(realpath "$HF_HOME_HOST")"
add_mount "$HF_HOME_HOST" rw

if [[ -n "${HF_HOME:-}" && "$HF_HOME" != "$HF_HOME_HOST" ]]; then
  echo "[run] ignoring ambient HF_HOME=$HF_HOME; using $HF_HOME_HOST" >&2
  echo "[run] (set RECON_HF_HOME to point elsewhere)" >&2
fi

TTY_FLAGS=()
[[ -t 0 && -t 1 ]] && TTY_FLAGS=(-it)

# HOME and the JIT extension cache live in the project: the container user has
# no home of its own, and caching the compiled tracers avoids a rebuild on
# every run.
in_container() {
  docker run --rm "${TTY_FLAGS[@]}" \
    --gpus all \
    --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    --shm-size=32g \
    --user "$(id -u):$(id -g)" \
    "${MOUNTS[@]}" \
    -w "$REPO_ROOT" \
    -e CUDA_VISIBLE_DEVICES="$GPU" \
    -e HOME="$REPO_ROOT/.cache/home" \
    -e TORCH_EXTENSIONS_DIR="$REPO_ROOT/.cache/torch_extensions" \
    -e PYTHONPATH="$REPO_ROOT/third_party/Hierarchical-Localization:$REPO_ROOT/third_party/3dgrut" \
    -e GLOG_logtostderr=1 \
    -e HF_HOME="$HF_HOME_HOST" \
    -e HUGGINGFACE_HUB_CACHE="$HF_HOME_HOST/hub" \
    "$IMAGE" "$@"
}

if [[ "$SHELL_MODE" -eq 1 ]]; then
  exec docker run --rm -it \
    --gpus all --ipc=host --shm-size=32g \
    --user "$(id -u):$(id -g)" \
    "${MOUNTS[@]}" -w "$REPO_ROOT" \
    -e CUDA_VISIBLE_DEVICES="$GPU" \
    -e HOME="$REPO_ROOT/.cache/home" \
    -e TORCH_EXTENSIONS_DIR="$REPO_ROOT/.cache/torch_extensions" \
    -e PYTHONPATH="$REPO_ROOT/third_party/Hierarchical-Localization:$REPO_ROOT/third_party/3dgrut" \
    -e GLOG_logtostderr=1 \
    -e HF_HOME="$HF_HOME_HOST" \
    -e HUGGINGFACE_HUB_CACHE="$HF_HOME_HOST/hub" \
    "$IMAGE" bash
fi

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Parsed on the host so a bad config fails before any container starts.
CFG_VARS="$(python3 - "$CONFIG" << 'PY'
import sys, yaml

try:
    with open(sys.argv[1]) as f:
        cfg = yaml.safe_load(f) or {}
except Exception as e:
    print(f"echo 'Error parsing config: {e}' >&2; exit 1")
    sys.exit(0)

kf = cfg.get("keyframe", {}) or {}
sfm = cfg.get("sfm", {}) or {}
rd = cfg.get("render", {}) or {}

print(f"KF_MAX_FRAMES={kf.get('max_frames', 1500)}")
print(f"KF_SAMPLE_STRIDE={kf.get('sample_stride', 8)}")
print(f"KF_MAX_MATCH_RATIO={kf.get('max_match_ratio', 0.35)}")
print(f"KF_MIN_AVG_MOTION={kf.get('min_avg_motion', 20)}")
print(f"KF_MIN_BLUR_SCORE={kf.get('min_blur_score', 80)}")

print(f"SFM_WINDOW_SIZE={sfm.get('window_size', 8)}")
print(f"SFM_LONG_RANGE='{sfm.get('long_range_steps', '16,32')}'")
print(f"SFM_QUADRATIC={str(sfm.get('quadratic', True)).lower()}")
print(f"SFM_FEATURE_CONF='{sfm.get('feature_conf', 'superpoint_max')}'")
print(f"SFM_MATCHER_CONF='{sfm.get('matcher_conf', 'superpoint+lightglue')}'")
print(f"SFM_CAMERA_MODEL='{sfm.get('camera_model', '')}'")
print(f"SFM_CAMERA_PARAMS='{sfm.get('camera_params', '')}'")

af = rd.get("artifixer", {}) or {}

print(f"RENDER_ALGORITHM='{rd.get('algorithm', '3dgut')}'")
print(f"RENDER_MODE='{rd.get('mode', 'continue')}'")
print(f"RENDER_CONFIG='{rd.get('config_name', '') or ''}'")
print(f"RENDER_USD_FORMAT='{rd.get('export_usd_format', 'nurec')}'")

pp = rd.get("post_processing", {}) or {}
pp_method = pp.get("method", "ppisp")
print(f"RENDER_PP_METHOD='{'null' if pp_method is None else pp_method}'")
print(f"RENDER_PP_CONTROLLER={str(pp.get('use_controller', True)).lower()}")
print(f"RENDER_PP_DISTILL_STEPS={pp.get('n_distillation_steps', 5000)}")

print(f"AF_ANCHOR_COUNT={af.get('anchor_count', 45)}")
print(f"AF_RECON_STEPS={af.get('reconstruction_steps', 10000)}")
print(f"AF_DISTILL_STEPS={af.get('distill_steps', 0)}")
print(f"AF_RENDER_TRAJECTORY='{af.get('render_trajectory', 'all_frames')}'")
print(f"AF_INFERENCE_PIPELINE='{af.get('inference_pipeline', 'bidirectional')}'")
print(f"AF_CHUNK_SIZE={af.get('bidirectional_chunk_size', 81)}")
print(f"AF_VERIFY_HASH={str(af.get('verify_hash', False)).lower()}")
PY
)"
eval "$CFG_VARS"

[[ -n "$ALGORITHM" ]] && RENDER_ALGORITHM="$ALGORITHM"
[[ -n "$MODE" ]] && RENDER_MODE="$MODE"

case "$RENDER_ALGORITHM" in
  3dgut|3dgrt|artifixer) ;;
  *) echo "Error: unknown algorithm '$RENDER_ALGORITHM' (3dgut|3dgrt|artifixer)." >&2; exit 1 ;;
esac
case "$RENDER_MODE" in
  continue|replace) ;;
  *) echo "Error: unknown mode '$RENDER_MODE' (continue|replace)." >&2; exit 1 ;;
esac
case "$RENDER_PP_METHOD" in
  ppisp|linear-to-srgb|null) ;;
  *) echo "Error: unknown render.post_processing.method '$RENDER_PP_METHOD'" \
          "(ppisp|linear-to-srgb|null)." >&2; exit 1 ;;
esac

IMAGES_DIR="$OUTPUT/images"
SFM_DIR="$OUTPUT/sfm"
RENDER_DIR="$OUTPUT/render"
UNDISTORTED_DIR="$SFM_DIR/undistorted"

banner() {
  echo ""
  echo "======================================"
  echo "$*"
  echo "======================================"
}

# ---------------------------------------------------------------------------
# Stage: keyframe
# ---------------------------------------------------------------------------
stage_keyframe() {
  banner "[keyframe] $VIDEO -> $IMAGES_DIR"
  in_container python3 src/keyframe.py \
    --video "$VIDEO" \
    --output "$IMAGES_DIR" \
    --max-frames "$KF_MAX_FRAMES" \
    --sample-stride "$KF_SAMPLE_STRIDE" \
    --max-match-ratio "$KF_MAX_MATCH_RATIO" \
    --min-avg-motion "$KF_MIN_AVG_MOTION" \
    --min-blur-score "$KF_MIN_BLUR_SCORE"

  local n
  n=$(find "$IMAGES_DIR" -maxdepth 1 -type f -iname "*.png" | wc -l)
  if [[ "$n" -eq 0 ]]; then
    echo "Error: key frame extraction produced no frames." >&2
    echo "Every frame was rejected. The usual cause is min_blur_score being too" >&2
    echo "high for this footage; lower 'keyframe.min_blur_score' in $CONFIG." >&2
    exit 1
  fi
  echo "[keyframe] wrote $n frames"
}

# ---------------------------------------------------------------------------
# Stage: sfm
# ---------------------------------------------------------------------------
stage_sfm() {
  local src_images="${1:-$IMAGES_DIR}"

  if [[ ! -d "$src_images" ]]; then
    echo "Error: image directory '$src_images' not found." >&2
    echo "Run the keyframe stage first, or pass --images." >&2
    exit 1
  fi

  local n
  n=$(find "$src_images" -maxdepth 1 -type f \( \
        -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" -o \
        -iname "*.bmp" -o -iname "*.tif" -o -iname "*.tiff" \) | wc -l)
  if [[ "$n" -eq 0 ]]; then
    echo "Error: no supported images in '$src_images' (jpg/jpeg/png/bmp/tif/tiff)." >&2
    exit 1
  fi
  echo "[sfm] using $n images from $src_images"

  banner "[sfm] $src_images -> $UNDISTORTED_DIR"

  local cmd=(python3 src/sfm.py
    --images "$src_images"
    --workspace "$SFM_DIR"
    --feature-conf "$SFM_FEATURE_CONF"
    --matcher-conf "$SFM_MATCHER_CONF"
    --window-size "$SFM_WINDOW_SIZE"
    --long-range-steps "$SFM_LONG_RANGE")

  [[ "$SFM_QUADRATIC" == "true" ]] && cmd+=(--quadratic)
  [[ -n "$SFM_CAMERA_MODEL"  && "$SFM_CAMERA_MODEL"  != "None" ]] && cmd+=(--camera-model "$SFM_CAMERA_MODEL")
  [[ -n "$SFM_CAMERA_PARAMS" && "$SFM_CAMERA_PARAMS" != "None" ]] && cmd+=(--camera-params "$SFM_CAMERA_PARAMS")

  in_container "${cmd[@]}"

  if [[ ! -d "$UNDISTORTED_DIR" ]]; then
    echo "Error: expected undistorted dataset at $UNDISTORTED_DIR but it is missing." >&2
    exit 1
  fi
}

# ---------------------------------------------------------------------------
# Stage: render
# ---------------------------------------------------------------------------
stage_render() {
  if [[ ! -d "$UNDISTORTED_DIR" ]]; then
    echo "Error: COLMAP dataset '$UNDISTORTED_DIR' not found. Run the sfm stage first." >&2
    exit 1
  fi

  banner "[render] $UNDISTORTED_DIR -> $RENDER_DIR  (algorithm=$RENDER_ALGORITHM, mode=$RENDER_MODE, post-processing=$RENDER_PP_METHOD)"

  local cmd=(python3 src/render.py
    --dataset "$UNDISTORTED_DIR"
    --output "$RENDER_DIR"
    --algorithm "$RENDER_ALGORITHM"
    --mode "$RENDER_MODE"
    --usd-format "$RENDER_USD_FORMAT"
    --post-processing "$RENDER_PP_METHOD"
    --distillation-steps "$RENDER_PP_DISTILL_STEPS")

  [[ "$RENDER_PP_CONTROLLER" == "true" ]] || cmd+=(--no-ppisp-controller)

  # Only override the per-algorithm default when the config sets one.
  [[ -n "$RENDER_CONFIG" ]] && cmd+=(--config-name "$RENDER_CONFIG")

  if [[ "$RENDER_ALGORITHM" == "artifixer" ]]; then
    if [[ ! -d "$REPO_ROOT/third_party/ArtiFixer" ]]; then
      echo "Error: algorithm 'artifixer' needs third_party/ArtiFixer." >&2
      echo "Run ./install.sh (without --skip-artifixer) to fetch it." >&2
      exit 1
    fi
    # Forwarded to src/artifixer.py after the '--' separator.
    cmd+=(--
      --anchor-count "$AF_ANCHOR_COUNT"
      --reconstruction-steps "$AF_RECON_STEPS"
      --render-trajectory "$AF_RENDER_TRAJECTORY"
      --inference-pipeline "$AF_INFERENCE_PIPELINE"
      --bidirectional-chunk-size "$AF_CHUNK_SIZE")
    [[ "$AF_DISTILL_STEPS" -gt 0 ]] && cmd+=(--distill-steps "$AF_DISTILL_STEPS")
    [[ "$AF_VERIFY_HASH" == "true" ]] && cmd+=(--verify-hash)
  fi

  in_container "${cmd[@]}"
}

# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------
case "$STAGE" in
  keyframe)
    stage_keyframe
    ;;
  sfm)
    # An explicit --images overrides the keyframe output.
    stage_sfm "${IMAGES:-$IMAGES_DIR}"
    ;;
  render)
    stage_render
    ;;
  all)
    if [[ -n "$IMAGES" ]]; then
      echo "[keyframe] skipped (--images given)"
      stage_sfm "$IMAGES"
    else
      stage_keyframe
      stage_sfm "$IMAGES_DIR"
    fi
    stage_render
    ;;
esac

banner "Done. Outputs in $OUTPUT"
echo "  images   : $IMAGES_DIR"
echo "  sfm      : $UNDISTORTED_DIR"
echo "  render   : $RENDER_DIR"
echo ""
echo "Exported USD:"
find "$RENDER_DIR" -name "*.usdz" -o -name "*.usd" -o -name "*.usda" 2>/dev/null | sed 's/^/  /' || true
