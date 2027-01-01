# Runtime for a locally compiled Linux client. The build script supplies a
# minimal context with just the binary. Mount the matching ROCm installation
# read-only at /opt/rocm when using the ROCm backend.
FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates libstdc++6 libdrm-amdgpu1 libnuma1 libelf1t64 libtinfo6 \
    libzstd1 libxml2 libedit2 libgomp1 libpciaccess0 \
    && rm -rf /var/lib/apt/lists/*
ENV HOME=/tmp/crowdgpt ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm \
    LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/llvm/lib
COPY --chmod=0755 crowdgpt-client /usr/local/bin/crowdgpt-client
USER 1000:1000
ENTRYPOINT ["/usr/local/bin/crowdgpt-client"]
CMD ["--help"]
