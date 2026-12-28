# What is in it and under which licences: image.py. Without a graphics card, for the tests:
#     docker build --build-arg BACKEND=cpu -t zozo src/real2sim/engines/zozo

FROM nvidia/cuda:13.2.0-devel-ubuntu24.04@sha256:f9492f2eea77fbc3d0c14fa8738f35946b42da72917bf5959d284ca39b4f209a AS workshop
ARG BACKEND=cuda
ENV TAG=2026-12-27-20-59 COMMIT=6be140eb846500457438b47b4ab64345ab150d82
ENV RELEASE_SHA256=ee4c9f0040899f583fcfc130d6b95a69f487f215b1d6278f3c5444b323d50adc
ENV PAGE=https://github.com/st-tech/ppf-contact-solver
RUN apt-get update -q \
 && apt-get install -qy --no-install-recommends build-essential ca-certificates curl git pkg-config python3 \
 && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.100.1

# The release. Unpacked by Python: GNU tar trips over the file system of Modal's containers now and then
RUN curl -sSfL -o /ppf.tar.gz $PAGE/releases/download/$TAG/ppf-contact-solver-$TAG-linux-x86_64.tar.gz \
 && echo "$RELEASE_SHA256  /ppf.tar.gz" | sha256sum -c \
 && python3 -c "import tarfile; tarfile.open('/ppf.tar.gz').extractall('/unpacked', filter='tar')" \
 && mv /unpacked/* /opt/ppf && rm /ppf.tar.gz

# Its kernels again, with our law. A tag can be moved: when it points elsewhere nothing is built. Architectures: T4, A10, L4 and L40S
RUN git clone -q --depth 1 --branch $TAG --filter=blob:none --no-checkout $PAGE /src && cd /src \
 && git sparse-checkout set --no-cone '/*' '!/blender_addon' '!/addon_host_tests' '!/examples' \
 && git checkout -q && test "$(git rev-parse HEAD)" = $COMMIT
COPY law.patch /
RUN cd /src && git apply /law.patch \
 && sed -i -E '/^cubin/{/ (75|86|89)$/!d}' crates/ppf-cts-compute/cuda/cuda_arch.txt \
 && /root/.cargo/bin/cargo build --release --locked -p ppf-cts-solver --features $BACKEND --target-dir /build

# Only the solver with our law stays, so that no run falls back to another one; and none of the GPL examples. Without the marker its
# Python may write outside of its own folder
RUN cd /opt/ppf && rm -r .ppf-selfcontained examples && find target -mindepth 1 -maxdepth 1 -not -name $BACKEND -exec rm -r {} + \
 && find bin -type f -not -name libppfbe_$BACKEND.so -delete \
 && case $BACKEND in \
      cuda) find /build -type f -name libppfbe_cuda.so -exec cp {} bin/ \; ;; \
      cpu) cp /build/release/ppf-contact-solver target/cpu/release/ ;; \
    esac

FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
RUN apt-get update -q && apt-get install -qy --no-install-recommends ca-certificates libgl1 libglib2.0-0t64 libgomp1
COPY --from=workshop /opt/ppf /opt/ppf
RUN ln -s /opt/ppf/python/bin/python3.12 /usr/local/bin/python
ENV PYTHONPATH=/opt/ppf
