# Environment image for the video -> 3D Gaussian reconstruction pipeline.
#
# The base image already ships CUDA 13.0, Python 3.12, torch 2.11.0+cu130 (with
# sm_120/Blackwell kernels), OpenCV built with FFmpeg, and most of 3DGRUT's
# Python dependencies. This image adds only what is missing.
#
# It deliberately contains no project code: src/ and third_party/ are bind
# mounted at run time, and run.sh puts third_party on PYTHONPATH. That keeps
# the image a pure environment and the source tree editable.
#
# Build via ./install.sh (which passes the UID/GID build args).

ARG BASE_IMAGE=artifixer:cuda13
FROM ${BASE_IMAGE}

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
    # check without pulling in a system OpenCV that would shadow the tuned cv2
    # build already in the base image.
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

# --- Python packages ---------------------------------------------------------
# Only what the base image lacks. hloc and 3dgrut themselves are NOT installed:
# they are mounted from third_party/ and put on PYTHONPATH by run.sh.
# pycolmap is pinned to the COLMAP version above so the sparse model written by
# pycolmap is read back by the CLI without format surprises.
# peft is the only ArtiFixer dependency the base image lacks (diffusers,
# transformers, accelerate and flash-attn are already there).
RUN pip install --no-cache-dir \
        "pycolmap==${PYCOLMAP_VERSION}" \
        piexif \
        simplejpeg \
        "nvidia-ncore>=19.0.0" \
        viser \
        plotly \
        gdown \
        peft && \
    pip install --no-cache-dir "lightglue @ git+https://github.com/cvg/LightGlue" && \
    pip install --no-cache-dir --no-build-isolation \
        "ppisp @ git+https://github.com/nv-tlabs/ppisp@v1.2.1"

# --- Host user ---------------------------------------------------------------
RUN if ! getent passwd ${UID} >/dev/null; then \
        getent group ${GID} >/dev/null || groupadd -g ${GID} ${USERNAME}; \
        useradd -u ${UID} -g ${GID} -M -s /bin/bash ${USERNAME}; \
    fi

LABEL org.opencontainers.image.description="keyframe + hloc/colmap SfM + 3DGRUT reconstruction environment"
