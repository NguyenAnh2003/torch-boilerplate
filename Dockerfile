FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-devel
# python 3.11.13

ENV LC_ALL C.UTF-8
# language

ARG DEBIAN_FRONTEND=noninteractive

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libtool \
    make \
    patch \
    subversion \
    unzip \
    valgrind \
    wget \
    zsh \
    zlib1g-dev \
    curl \
    vim \
    tmux \
    htop \
    libssl-dev \
    autoconf \
    automake \
    bzip2 \
    ca-certificates \
    g++ \
    gfortran \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir \
    pip install --no-cache-dir requirements.txt

ENV PYTHONPATH /workspace:$PYTHONPATH