# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

ARG NGC_BASE_IMAGE=nvcr.io/nvidia/pytorch:26.10-py3
FROM ${NGC_BASE_IMAGE}

ARG INSTALL_MAMBA_KERNELS=0

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/composite-venv \
    PATH="/opt/composite-venv/bin:${PATH}" \
    HOME=/tmp/gpu-home

# The base image's PyTorch headers require C++20, while mamba-ssm's setup.py
# compiles with C++17, so the optional mamba build patches the flag.
RUN python -m venv --system-site-packages /opt/composite-venv \
    && /opt/composite-venv/bin/python -m pip install \
       "wandb==0.30.0" "datasets==5.0.1" "transformers>=5.6.0" "safetensors==0.8.0" "scipy>=1.9" \
    && /opt/composite-venv/bin/python -m pip install --no-deps \
       "peft==0.21.0" "accelerate==1.15.0" \
    && if [ "${INSTALL_MAMBA_KERNELS}" = "1" ]; then \
           /opt/composite-venv/bin/python -m pip install "ninja==1.13.2" \
           && CAUSAL_CONV1D_FORCE_BUILD=TRUE CAUSAL_CONV1D_SKIP_CUDA_BUILD=FALSE \
               /opt/composite-venv/bin/python -m pip install --no-deps --no-build-isolation \
               "causal-conv1d==1.7.0" \
           && mkdir -p /tmp/mamba-src && cd /tmp/mamba-src \
           && /opt/composite-venv/bin/python -m pip download --no-deps --no-build-isolation \
               --no-binary :all: \
               "mamba-ssm==2.3.2.post1" \
           && tar xzf mamba_ssm-2.3.2.post1.tar.gz \
           && cd mamba_ssm-2.3.2.post1 \
           && sed -i 's/-std=c++17/-std=c++20/g' setup.py \
           && grep -q -- "-std=c++20" setup.py \
           && ! grep -q -- "-std=c++17" setup.py \
           && MAMBA_FORCE_BUILD=TRUE MAMBA_SKIP_CUDA_BUILD=FALSE \
               /opt/composite-venv/bin/python -m pip install --no-deps --no-build-isolation . \
           && cd / && rm -rf /tmp/mamba-src; \
       fi \
    && printf '#!/bin/sh\nexec python -m torch.distributed.run "$@"\n' \
       > /opt/composite-venv/bin/torchrun \
    && chmod +x /opt/composite-venv/bin/torchrun \
    && mkdir -p /tmp/gpu-home \
    && chmod 1777 /tmp/gpu-home

WORKDIR /workspace/model-distillation-finetuning-recipes

CMD ["bash"]
