FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies & Chromium directly from Debian repositories
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    wget \
    gnupg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libgomp1 \
    ffmpeg \
    libpq-dev \
    chromium \
    chromium-driver \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/

# 1. Upgrade pip
RUN pip install --no-cache-dir --upgrade pip

# 2. Pre-install PyTorch, Torchvision, and timm (required for Swin backbone)
RUN pip install --no-cache-dir torch torchvision timm

# 3. Install Detectron2
RUN pip install --no-cache-dir --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'

# 4. Install Mask2Former Python package directly
RUN git clone https://github.com/facebookresearch/Mask2Former.git /tmp/Mask2Former && \
    cp -r /tmp/Mask2Former/mask2former /usr/local/lib/python3.10/site-packages/ && \
    rm -rf /tmp/Mask2Former

# 5. Install remaining requirements
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app/