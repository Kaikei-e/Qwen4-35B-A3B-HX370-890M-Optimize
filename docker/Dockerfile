# Multi-stage clean-room source build for Qwen4-35B-A3B (Vulkan RADV + Zen 5)
# NOTE: ubuntu:26.04 provides GCC 15 + Mesa 26.2 (required for -march=znver5 and gfx1150 RADV fixes).
# On ubuntu:24.04 (GCC 13), override CPU_ARCH=x86-64-v3 or install gcc-14.
ARG BASE_IMAGE=ubuntu:26.04
FROM ${BASE_IMAGE} AS build

ARG LLAMA_CPP_COMMIT=0447d8f3f12628cf0277c253d0e3291a64922957
ARG CPU_ARCH=native
# Fetch optional unmerged upstream PRs directly from GitHub by pinned commit SHA + SHA-256
# instead of redistributing unmerged third-party diffs in this repository.
# Set APPLY_UPSTREAM_OPEN_PRS=0 to build with merged upstream PRs + this repo's original patches only.
ARG APPLY_UPSTREAM_OPEN_PRS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake curl git mold ninja-build ca-certificates \
    libvulkan-dev glslc glslang-tools spirv-tools libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git init llama.cpp \
    && cd llama.cpp \
    && git remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git fetch --depth 1 origin "${LLAMA_CPP_COMMIT}" \
    && git checkout FETCH_HEAD

# Optional upstream open PRs fetched directly from GitHub (verified by commit SHA + SHA-256):
#   - PR #35994 (nartovm): vulkan: skip empty columns in the scalar MUL_MAT_ID shaders
#   - PR #36116 (Vim-01):  vulkan: use 64x128 tile and BK_STEP=2 for cm1 int8 MMQ on AMD_RDNA3
RUN cd /src/llama.cpp && set -e && if [ "${APPLY_UPSTREAM_OPEN_PRS}" = "1" ]; then \
      curl -fsSL "https://github.com/ggml-org/llama.cpp/commit/d12f7056ba90548c279876dd2d6ed788eb80b719.patch" -o /tmp/pr35994.patch; \
      echo "f3773ea3870233e200152e72b82b8953e58681a750c7f1408cd2bc63494a0bbf  /tmp/pr35994.patch" | sha256sum -c -; \
      git apply /tmp/pr35994.patch; \
      curl -fsSL "https://github.com/ggml-org/llama.cpp/commit/90425cc0da1dceadc2607e3304257a18d4b2656d.patch" -o /tmp/pr36116.patch; \
      echo "c207b37b23dcac2997cc157e55079050fb941678f111c468ef13c4a162c93cbb  /tmp/pr36116.patch" | sha256sum -c -; \
      git apply /tmp/pr36116.patch; \
      rm -f /tmp/pr35994.patch /tmp/pr36116.patch; \
    fi

COPY patches/ /tmp/patches/
RUN cd /src/llama.cpp && set -e \
    && for p in /tmp/patches/*.patch; do \
         echo "Applying $p"; \
         git apply "$p"; \
       done

RUN cmake -S /src/llama.cpp -B /build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_VULKAN=ON \
    -DGGML_NATIVE=OFF \
    -DCMAKE_C_FLAGS="-march=${CPU_ARCH} -O3" \
    -DCMAKE_CXX_FLAGS="-march=${CPU_ARCH} -O3" \
    -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=mold" \
    -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=mold" \
    -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TESTS=ON \
    && cmake --build /build --target llama-server llama-perplexity llama-quantize llama-tokenize test-backend-ops -j"$(nproc)"

FROM ${BASE_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends \
    libvulkan1 mesa-vulkan-drivers libcurl4t64 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=build /build/bin/ /app/
ENV LD_LIBRARY_PATH=/app
ENTRYPOINT ["/app/llama-server"]
