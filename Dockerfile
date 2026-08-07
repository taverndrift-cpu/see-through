# Hugging Face Space (Docker SDK) for the customized See-through fork.
# Requires GPU hardware (T4/A10G or similar) — the pipeline hardcodes CUDA.
#
# NOTE: verify this base image tag still exists on Docker Hub / nvcr.io at
# deploy time (NVIDIA rotates older CUDA image tags); swap to the closest
# available cuda:12.8.x-cudnn-runtime-ubuntu24.04 tag if this one is gone.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH
WORKDIR /home/user/app

COPY --chown=user . /home/user/app
USER user

# Match the versions pinned in README.md's documented environment setup.
RUN python3 -m pip install --user --upgrade pip && \
    python3 -m pip install --user torch==2.8.0+cu128 torchvision==0.23.0+cu128 torchaudio==2.8.0+cu128 \
        --index-url https://download.pytorch.org/whl/cu128 && \
    python3 -m pip install --user --no-build-isolation -r requirements-space.txt

RUN ln -sf common/assets assets

EXPOSE 7860
CMD ["python3", "app.py"]
