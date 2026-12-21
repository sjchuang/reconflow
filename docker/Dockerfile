# Environment image for the video -> 3D Gaussian reconstruction pipeline.
#
# Built on NVIDIA's NGC PyTorch image for its Ubuntu 24.04 / Python 3.12
# userland and build tooling. Its CUDA toolkit and torch are replaced below
# with CUDA 13.0 and a cu130 torch wheel, which carry the sm_120 (Blackwell)
# kernels; everything else the pipeline needs is installed on top.
#
# It deliberately contains no project code: src/ and third_party/ are bind
# mounted at run time, and run.sh puts third_party on PYTHONPATH. That keeps
# the image a pure environment and the source tree editable.
#
# Build via ./install.sh (which passes the UID/GID build args).

ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.04-py3
FROM ${BASE_IMAGE}

ARG TORCH_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
# Keep in step with third_party/3dgrut/scripts/install_slangc.sh.
ARG SLANGC_VERSION=2026.5.2
ARG COLMAP_TAG=4.1.1
ARG PYCOLMAP_VERSION=4.1.1
ARG BUILD_JOBS=16

# Host user, so pipeline outputs written into the mounted project are not
# root-owned. A passwd entry is required as well: without one,
# getpass.getuser() raises KeyError inside torch's inductor cache setup
# (reached via a torchvision import) and every stage dies on startup.
ARG UID=1000
ARG GID=1000
ARG USERNAME=runner

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

# --- CUDA 13 toolkit ---------------------------------------------------------
# 3DGRUT JIT-compiles its tracers with nvcc against the installed torch, so the
# toolkit has to match the cu130 wheel below; the base image ships CUDA 12.
# x86_64 only: the keyring URL and the slangc tarball below are per-arch.
RUN wget -qO /tmp/cuda-keyring.deb \
        https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb && \
    dpkg -i /tmp/cuda-keyring.deb && rm /tmp/cuda-keyring.deb && \
    apt-get update -qq && \
    apt-get install -y --no-install-recommends \
        cuda-toolkit-13-0 wget git curl libgl1-mesa-dev libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda-13.0
ENV PATH=${CUDA_HOME}/bin:${PATH}

# --- System packages (COLMAP build + runtime dependencies) -------------------
RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends \
        ninja-build build-essential \
        libboost-program-options-dev libboost-graph-dev libboost-system-dev \
        libeigen3-dev libflann-dev libfreeimage-dev libmetis-dev \
        libgoogle-glog-dev libgtest-dev libgmock-dev libsqlite3-dev \
        libglew-dev libceres-dev libcgal-dev libcurl4-openssl-dev libssl-dev \
        libblas-dev liblapack-dev libsuitesparse-dev \
        libopenimageio-dev openimageio-tools && \
    rm -rf /var/lib/apt/lists/* && \
    # Ubuntu ships an OpenImageIO CMake config that advertises an opencv4
    # include dir the package does not provide. An empty dir satisfies the
    # check without pulling in a system OpenCV that would shadow the pip cv2
    # installed below.
    mkdir -p /usr/include/opencv4

# --- COLMAP ------------------------------------------------------------------
# src/sfm.py shells out to `colmap image_undistorter`, and the pipeline cannot
# produce a 3DGRUT-ready dataset without it. Ubuntu 24.04 only packages COLMAP
# 3.9.1, which predates the pycolmap (>=3.13) HLoc requires, so COLMAP is built
# from the tag matching the installed pycolmap. Only CPU paths are used
# (image_undistorter, model_converter), hence CUDA/GUI/ONNX off.
# BUILD_SHARED_LIBS=OFF because COLMAP's shared-library link line omits
# libcolmap_mvs and fails to link.
RUN git clone --depth 1 --branch ${COLMAP_TAG} https://github.com/colmap/colmap.git /opt/src/colmap && \
    cmake -S /opt/src/colmap -B /opt/src/colmap/build -GNinja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DCUDA_ENABLED=OFF \
        -DGUI_ENABLED=OFF \
        -DOPENGL_ENABLED=OFF \
        -DONNX_ENABLED=OFF \
        -DCGAL_ENABLED=OFF \
        -DIPO_ENABLED=OFF \
        -DTESTS_ENABLED=OFF \
        -DBUILD_SHARED_LIBS=OFF && \
    cmake --build /opt/src/colmap/build --parallel ${BUILD_JOBS} && \
    cmake --install /opt/src/colmap/build && \
    rm -rf /opt/src/colmap

# --- PyTorch -----------------------------------------------------------------
# The base image pins its own package set through the constraint file pip is
# pointed at. Replace it with a single pin on the torch installed here, so no
# later `pip install` can swap in the default (non-cu130) wheel from PyPI.
RUN echo "torch==${TORCH_VERSION}" > /etc/pip/constraint.txt && \
    pip install --no-cache-dir \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
        --index-url https://download.pytorch.org/whl/cu130

# --- slangc ------------------------------------------------------------------
# 3DGUT compiles its Slang kernels by shelling out to `slangc` on PATH.
RUN wget -qO /tmp/slang.tar.gz \
        "https://github.com/shader-slang/slang/releases/download/v${SLANGC_VERSION}/slang-${SLANGC_VERSION}-linux-x86_64.tar.gz" && \
    tar -xzf /tmp/slang.tar.gz -C /usr/local && rm /tmp/slang.tar.gz

# --- Python packages ---------------------------------------------------------
# hloc and 3dgrut themselves are NOT installed: they are mounted from
# third_party/ and put on PYTHONPATH by run.sh. What is installed here is their
# dependencies (third_party/3dgrut/pyproject.toml + requirements_extra.txt,
# third_party/Hierarchical-Localization/requirements.txt) and what src/ uses.
#
# The base image's own cv2 is removed first: it would shadow the pip wheel,
# which is the one built with FFmpeg (src/keyframe.py decodes video with it).
# OpenCV stays on 4.x, the line hloc and 3dgrut are written against.
#
# --upgrade is deliberate. OpenCV >= 4.12 requires numpy 2, while the base
# image's scipy, matplotlib and friends are builds against its own numpy;
# upgrading everything listed replaces them with PyPI wheels that agree with
# each other. torch is held in place by the constraint file above.
#
# pycolmap is pinned to the COLMAP version above so the sparse model written by
# pycolmap is read back by the CLI without format surprises.
RUN (pip uninstall -y opencv opencv-python opencv-python-headless || true) && \
    rm -rf "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"/cv2* && \
    pip install --no-cache-dir --upgrade \
        "setuptools==78.1.1" \
        "opencv-python>=4.12,<5" \
        "pycolmap==${PYCOLMAP_VERSION}" \
        numpy scipy matplotlib pillow tqdm h5py imageio \
        kornia torchmetrics einops \
        hydra-core omegaconf addict dataclasses_json fire msgpack rich \
        plyfile scikit-learn tensorboard wandb \
        piexif simplejpeg \
        "nvidia-ncore>=19.0.0" \
        "usd-core>=26.5" \
        viser plotly gdown && \
    pip install --no-cache-dir "lightglue @ git+https://github.com/cvg/LightGlue" && \
    pip install --no-cache-dir --no-build-isolation \
        "ppisp @ git+https://github.com/nv-tlabs/ppisp@v1.2.1" \
        "fused-ssim @ git+https://github.com/rahul-goel/fused-ssim@1272e21a282342e89537159e4bad508b19b34157"

# Fail the build, not the first run, if the pieces above do not line up.
RUN python3 -c "import torch, torchvision, cv2, numpy, scipy, sklearn, matplotlib, h5py; \
import kornia, pycolmap, lightglue, ppisp, fused_ssim, ncore.data, pxr, viser; \
assert torch.version.cuda.startswith('13'), torch.version.cuda; \
assert 'FFMPEG:                      YES' in cv2.getBuildInformation(); \
print('torch', torch.__version__, '| torchvision', torchvision.__version__, \
      '| numpy', numpy.__version__, '| cv2', cv2.__version__)" && \
    nvcc --version | grep -q "release 13\." && \
    test "$(slangc -version 2>&1)" = "${SLANGC_VERSION}"

# --- Host user ---------------------------------------------------------------
RUN if ! getent passwd ${UID} >/dev/null; then \
        getent group ${GID} >/dev/null || groupadd -g ${GID} ${USERNAME}; \
        useradd -u ${UID} -g ${GID} -M -s /bin/bash ${USERNAME}; \
    fi

LABEL org.opencontainers.image.description="keyframe + hloc/colmap SfM + 3DGRUT reconstruction environment"
