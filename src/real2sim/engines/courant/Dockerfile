# What is in it and under which licences: image.py.
#     docker build -t courant src/real2sim/engines/courant
FROM ghcr.io/opencourant/opencourant:latest-20261011@sha256:31f53aab37da92e77831e6d276280cac34dfa9b415d3e3f7d495c3b07b2b8093
RUN dnf -qy install python3.12 python3.12-pip && dnf clean all \
 && python3.12 -m pip install -q --no-cache-dir --root-user-action ignore numpy==2.5.5 pillow==13.0.0 scipy==1.18.1 \
 && ln -s /usr/bin/python3.12 /usr/local/bin/python
