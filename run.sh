#!/usr/bin/env bash
#
# Run the reconstruction pipeline, whole or one stage at a time.
# Every stage runs in the Python environment ./install.sh creates in .venv.
#
# Stages:
#   keyframe   video            -> <project>/images/
#   sfm        <project>/images/ -> <project>/sfm/undistorted/
#   render     <project>/sfm/undistorted -> <project>/render/
#   dense      <project>/sfm/undistorted -> <project>/dense/   (optional)
#   all        keyframe + sfm + render (skips keyframe when --images is given)
#   viewer     browse <project> in the browser: key frames, point cloud, rendering
#
# <project> is the directory given with --project. It holds everything a run
# produces, and each stage looks there for the previous stage's result.

set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$REPO_ROOT/.venv"

usage() {
  cat << 'EOF'
Usage:
  ./run.sh <stage> [options]

Stages:
  all         Run keyframe -> sfm -> render.
  keyframe    Extract key frames from a video (SuperPoint + SuperGlue).
  sfm         HLoc + COLMAP sparse reconstruction, poses and undistortion.
  render      3DGRUT training and USD export.
  dense       Densify the SfM point cloud (LoFTR matches triangulated under
              the SfM poses). Optional: not part of 'all', needs only 'sfm'.
  viewer      Open an interactive viewer on a project: key frames, the SfM
              point cloud and the trained rendering, whichever exist so far.

Options:
  -v, --video PATH     Input video. Required by 'keyframe', and by 'all'
                       unless --images is given.
  -i, --images PATH    Existing image directory. Skips key frame extraction.
  -p, --project PATH   Project directory: every stage writes its results here
                       and reads the previous stage's from here. Required.
  -c, --config PATH    Config file (default: ./config.yaml).
  -g, --gpu ID         GPU index to use (default: 0).
  -a, --algorithm A    Render algorithm: 3dgut | 3dgrt.
                       Overrides render.algorithm in the config.
  -m, --mode M         Render mode: continue | replace.
                       Overrides render.mode in the config.
      --pairing P      SfM image pairing: sequential | exhaustive.
                       Overrides sfm.pairing in the config.
      --tag-size M     Side, in metres, of the AprilTag in the footage: the
                       sfm stage scales the reconstruction to metres with it.
                       0 leaves the scale arbitrary. Overrides sfm.tag_size.
      --port PORT      Viewer port (default: 8080).
      --host ADDR      Viewer address (default: 127.0.0.1; use 0.0.0.0 to
                       reach it from another machine).
      --shell          Open an interactive shell in the environment instead.
  -h, --help           Show this message.

Layout produced under --project:
  images/              key frames (keyframe stage, or a copy of --images)
  sfm/                 HLoc workspace; sfm/undistorted is the COLMAP dataset
  render/              3DGRUT checkpoints, renders and exported USD
  dense/               densified point cloud: points.ply and its COLMAP model

Examples:
  ./run.sh all      --video data/clip.mp4 --project runs/clip
  ./run.sh all      --images data/frames  --project runs/frames
  ./run.sh keyframe --video data/clip.mp4 --project runs/clip
  ./run.sh sfm      --project runs/clip
  ./run.sh render   --project runs/clip
  ./run.sh render   --project runs/clip --algorithm 3dgrt --mode replace
  ./run.sh dense    --project runs/clip
  ./run.sh viewer   --project runs/clip
EOF
  exit "${1:-1}"
}

[[ $# -eq 0 ]] && usage 1

STAGE="$1"; shift
case "$STAGE" in
  all|keyframe|sfm|render|dense|viewer) ;;
  -h|--help) usage 0 ;;
  *) echo "Error: unknown stage '$STAGE'." >&2; usage 1 ;;
esac

VIDEO=""
IMAGES=""
PROJECT=""
CONFIG="$REPO_ROOT/config.yaml"
GPU="0"
ALGORITHM=""
MODE=""
PAIRING=""
TAG_SIZE=""
PORT="8080"
HOST="127.0.0.1"
SHELL_MODE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -v|--video)   VIDEO="$2"; shift 2 ;;
    -i|--images)  IMAGES="$2"; shift 2 ;;
    -p|--project) PROJECT="$2"; shift 2 ;;
    -c|--config)  CONFIG="$2"; shift 2 ;;
    -g|--gpu)     GPU="$2"; shift 2 ;;
    -a|--algorithm) ALGORITHM="$2"; shift 2 ;;
    -m|--mode)      MODE="$2"; shift 2 ;;
    --pairing)    PAIRING="$2"; shift 2 ;;
    --tag-size)   TAG_SIZE="$2"; shift 2 ;;
    --port)       PORT="$2"; shift 2 ;;
    --host)       HOST="$2"; shift 2 ;;
    --shell)      SHELL_MODE=1; shift ;;
    -h|--help)    usage 0 ;;
    *) echo "Error: unknown argument '$1'." >&2; usage 1 ;;
  esac
done

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
if [[ ! -x "$VENV/bin/python3" || ! -f "$VENV/reconflow.env" ]]; then
  echo "Error: no Python environment at $VENV. Run ./install.sh first." >&2
  exit 1
fi

if [[ -z "$PROJECT" && "$SHELL_MODE" -eq 0 ]]; then
  echo "Error: --project is required." >&2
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
if [[ "$STAGE" == "viewer" && -n "$PROJECT" && ! -d "$PROJECT" ]]; then
  echo "Error: project directory '$PROJECT' not found." >&2
  exit 1
fi
if [[ -n "$PROJECT" ]]; then
  mkdir -p "$PROJECT"
  PROJECT="$(realpath "$PROJECT")"
fi

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
# install.sh records the CUDA toolkit it built against, so the tracers are
# recompiled with the same one if their cache is ever cleared.
source "$VENV/reconflow.env"

# slangc and ninja live in the venv's bin/; nvcc in the toolkit's.
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"

# hloc and 3dgrut are used straight from their submodules. Set rather than
# extended, so nothing from the caller's PYTHONPATH leaks into a run.
export PYTHONPATH="$REPO_ROOT/third_party/Hierarchical-Localization:$REPO_ROOT/third_party/3dgrut"

# The JIT-compiled tracers are cached in the project, next to the tree they
# were built from, which avoids a rebuild on every run.
mkdir -p "$REPO_ROOT/.cache/torch_extensions"
export TORCH_EXTENSIONS_DIR="$REPO_ROOT/.cache/torch_extensions"

export CUDA_VISIBLE_DEVICES="$GPU"
export GLOG_logtostderr=1

cd "$REPO_ROOT"

if [[ "$SHELL_MODE" -eq 1 ]]; then
  echo "[run] shell with the pipeline environment; exit to leave."
  exec bash --init-file <(echo '[[ -f ~/.bashrc ]] && source ~/.bashrc; source "'"$VENV"'/bin/activate"')
fi

# ---------------------------------------------------------------------------
# Stage: viewer
# ---------------------------------------------------------------------------
# Reads no config and produces nothing, so it runs before the config is parsed
# and replaces this shell: Ctrl-C stops the viewer and returns to the prompt.
if [[ "$STAGE" == "viewer" ]]; then
  exec python3 src/viewer.py --project "$PROJECT" --host "$HOST" --port "$PORT"
fi

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
# Parsed up front so a bad config fails before any stage starts.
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
dn = cfg.get("dense", {}) or {}

print(f"KF_MAX_FRAMES={kf.get('max_frames', 1500)}")
print(f"KF_SAMPLE_STRIDE={kf.get('sample_stride', 8)}")
print(f"KF_MAX_MATCH_RATIO={kf.get('max_match_ratio', 0.35)}")
print(f"KF_MIN_AVG_MOTION={kf.get('min_avg_motion', 20)}")
print(f"KF_MIN_BLUR_SCORE={kf.get('min_blur_score', 80)}")

print(f"SFM_PAIRING='{sfm.get('pairing', 'sequential')}'")
print(f"SFM_TAG_SIZE='{sfm.get('tag_size', 0) or 0}'")
print(f"SFM_TAG_FAMILY='{sfm.get('tag_family', '36h11')}'")
print(f"SFM_WINDOW_SIZE={sfm.get('window_size', 8)}")
print(f"SFM_LONG_RANGE='{sfm.get('long_range_steps', '16,32')}'")
print(f"SFM_QUADRATIC={str(sfm.get('quadratic', True)).lower()}")
print(f"SFM_FEATURE_CONF='{sfm.get('feature_conf', 'superpoint_max')}'")
print(f"SFM_MATCHER_CONF='{sfm.get('matcher_conf', 'superpoint+lightglue')}'")
print(f"SFM_CAMERA_MODEL='{sfm.get('camera_model', '')}'")
print(f"SFM_CAMERA_PARAMS='{sfm.get('camera_params', '')}'")

print(f"DENSE_NUM_MATCHED={dn.get('num_matched', 8)}")
print(f"DENSE_RESIZE_MAX={dn.get('resize_max', 1600)}")
print(f"DENSE_MIN_TRACK_LENGTH={dn.get('min_track_length', 3)}")
print(f"DENSE_MAX_REPROJ_ERROR={dn.get('max_reproj_error', 2.0)}")

print(f"RENDER_ALGORITHM='{rd.get('algorithm', '3dgut')}'")
print(f"RENDER_MODE='{rd.get('mode', 'continue')}'")
print(f"RENDER_CONFIG='{rd.get('config_name', '') or ''}'")
print(f"RENDER_USD_FORMAT='{rd.get('export_usd_format', 'nurec')}'")

pp = rd.get("post_processing", {}) or {}
pp_method = pp.get("method", "ppisp")
print(f"RENDER_PP_METHOD='{'null' if pp_method is None else pp_method}'")
print(f"RENDER_PP_CONTROLLER={str(pp.get('use_controller', True)).lower()}")
print(f"RENDER_PP_DISTILL_STEPS={pp.get('n_distillation_steps', 5000)}")
PY
)"
eval "$CFG_VARS"

[[ -n "$ALGORITHM" ]] && RENDER_ALGORITHM="$ALGORITHM"
[[ -n "$MODE" ]] && RENDER_MODE="$MODE"
[[ -n "$PAIRING" ]] && SFM_PAIRING="$PAIRING"
[[ -n "$TAG_SIZE" ]] && SFM_TAG_SIZE="$TAG_SIZE"

case "$RENDER_ALGORITHM" in
  3dgut|3dgrt) ;;
  *) echo "Error: unknown algorithm '$RENDER_ALGORITHM' (3dgut|3dgrt)." >&2; exit 1 ;;
esac
case "$SFM_PAIRING" in
  sequential|exhaustive) ;;
  *) echo "Error: unknown pairing '$SFM_PAIRING' (sequential|exhaustive)." >&2; exit 1 ;;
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

IMAGES_DIR="$PROJECT/images"
SFM_DIR="$PROJECT/sfm"
RENDER_DIR="$PROJECT/render"
DENSE_DIR="$PROJECT/dense"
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
  python3 src/keyframe.py \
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

  banner "[sfm] $src_images -> $UNDISTORTED_DIR  (pairing=$SFM_PAIRING)"

  local cmd=(python3 src/sfm.py
    --images "$src_images"
    --workspace "$SFM_DIR"
    --feature-conf "$SFM_FEATURE_CONF"
    --matcher-conf "$SFM_MATCHER_CONF"
    --pairing "$SFM_PAIRING"
    --window-size "$SFM_WINDOW_SIZE"
    --long-range-steps "$SFM_LONG_RANGE"
    --tag-size "$SFM_TAG_SIZE"
    --tag-family "$SFM_TAG_FAMILY")

  [[ "$SFM_QUADRATIC" == "true" ]] && cmd+=(--quadratic)
  [[ -n "$SFM_CAMERA_MODEL"  && "$SFM_CAMERA_MODEL"  != "None" ]] && cmd+=(--camera-model "$SFM_CAMERA_MODEL")
  [[ -n "$SFM_CAMERA_PARAMS" && "$SFM_CAMERA_PARAMS" != "None" ]] && cmd+=(--camera-params "$SFM_CAMERA_PARAMS")

  "${cmd[@]}"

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

  banner "[render] $UNDISTORTED_DIR -> $RENDER_DIR  (algorithm=$RENDER_ALGORITHM, mode=$RENDER_MODE)"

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

  "${cmd[@]}"
}

# ---------------------------------------------------------------------------
# Stage: dense
# ---------------------------------------------------------------------------
stage_dense() {
  if [[ ! -d "$UNDISTORTED_DIR" ]]; then
    echo "Error: COLMAP dataset '$UNDISTORTED_DIR' not found. Run the sfm stage first." >&2
    exit 1
  fi

  banner "[dense] $UNDISTORTED_DIR -> $DENSE_DIR"

  python3 src/dense.py \
    --dataset "$UNDISTORTED_DIR" \
    --output "$DENSE_DIR" \
    --num-matched "$DENSE_NUM_MATCHED" \
    --resize-max "$DENSE_RESIZE_MAX" \
    --min-track-length "$DENSE_MIN_TRACK_LENGTH" \
    --max-reproj-error "$DENSE_MAX_REPROJ_ERROR"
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
  dense)
    stage_dense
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

banner "Done. Project: $PROJECT"
echo "  images   : $IMAGES_DIR"
echo "  sfm      : $UNDISTORTED_DIR"
echo "  render   : $RENDER_DIR"
[[ -f "$DENSE_DIR/points.ply" ]] && echo "  dense    : $DENSE_DIR/points.ply"
echo ""
echo "Exported USD:"
find "$RENDER_DIR" -name "*.usdz" -o -name "*.usd" -o -name "*.usda" 2>/dev/null | sed 's/^/  /' || true
