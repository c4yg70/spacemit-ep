#!/bin/bash
set -e
# Some Edge devices only have limited disk space, use this option to exclude some package
DEVICE_TYPE=${1:-Normal}

echo "DEVICE_TYPE: $DEVICE_TYPE"

echo 'debconf debconf/frontend select Noninteractive' | debconf-set-selections

rm -rf /etc/apt/sources.list.d/nvidia*
rm -rf /etc/apt/sources.list.d/cuda*

apt update && apt install -y software-properties-common lsb-release

version=$(lsb_release -rs | cut -d. -f1)

# 根据 Ubuntu 版本自动选择 Python 版本
case "$version" in
    "20")
        PYTHON_VER="3.8"
        ;;
    "22")
        PYTHON_VER="3.10"
        ;;
    "24")
        PYTHON_VER="3.12"
        ;;
    *)
        echo "不支持的Ubuntu版本：$version"
        exit 1
        ;;
esac

echo "检测到 Ubuntu $version.x，使用 Python $PYTHON_VER"

case "$version" in
    "20")
        echo "检测到Ubuntu 20.x版本，开始安装对应软件包..."
        apt install -y --no-install-recommends libssl1.1 python
echo "
deb http://mirrors.aliyun.com/ubuntu/ focal main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ focal main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ focal-security main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ focal-security main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ focal-updates main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ focal-updates main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ focal-backports main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ focal-backports main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ focal-proposed main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ focal-proposed main restricted universe multiverse
" > /etc/apt/sources.list
        add-apt-repository ppa:ubuntu-toolchain-r/test
        apt-get install gcc-11 g++-11 -y
        ;;
    "22")
        echo "检测到Ubuntu 22.x版本，开始安装对应软件包..."
        apt install -y --no-install-recommends libssl3
        echo "
deb http://mirrors.aliyun.com/ubuntu/ jammy main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ jammy main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ jammy-security main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ jammy-security main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ jammy-updates main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ jammy-updates main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ jammy-backports main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ jammy-backports main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ jammy-proposed main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ jammy-proposed main restricted universe multiverse
" > /etc/apt/sources.list
        ;;
    "24")
        echo "检测到Ubuntu 24.x版本，开始安装对应软件包..."
        apt install -y --no-install-recommends libssl3
        echo "
deb http://mirrors.aliyun.com/ubuntu/ noble main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ noble main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ noble-security main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ noble-security main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ noble-updates main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ noble-updates main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ noble-backports main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ noble-backports main restricted universe multiverse
deb http://mirrors.aliyun.com/ubuntu/ noble-proposed main restricted universe multiverse
deb-src http://mirrors.aliyun.com/ubuntu/ noble-proposed main restricted universe multiverse
" > /etc/apt/sources.list
        ;;
    *)
        echo "不支持的Ubuntu版本：$version"
        exit 1
        ;;
esac

apt update
apt install -y --no-install-recommends autotools-dev \
    automake \
    build-essential \
    git apt-transport-https apt-utils \
    ca-certificates \
    pkg-config \
    wget \
    zlib1g \
    zlib1g-dev \
    libssl-dev \
    curl libcurl4-openssl-dev \
    autoconf \
    sudo \
    gfortran \
    python3-dev \
    language-pack-en \
    libcurl4 \
    libkrb5-3 \
    libtinfo-dev \
    libtool \
    openssh-server \
    aria2 \
    bzip2 \
    unzip \
    zip \
    rsync libunwind8 libpng-dev libexpat1-dev \
    python3-setuptools python3-wheel python3-pip python3-dev \
    openjdk-11-jdk \
    graphviz net-tools lsof gdb gdbserver clang-format \
    vim ninja-build clang lld libedit-dev libxml2-dev python3-packaging \
    telnet net-tools iputils-ping

locale-gen zh_CN.UTF-8
update-locale LANG=zh_CN.UTF-8
echo "PermitRootLogin yes" >> /etc/ssh/sshd_config

update-alternatives --install /usr/bin/python python /usr/bin/python${PYTHON_VER} 1
update-alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VER} 1
update-alternatives --install /usr/bin/python3 python3 /usr/bin/python${PYTHON_VER} 2
update-alternatives --set python3 /usr/bin/python${PYTHON_VER}

pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

rm -rf /var/lib/apt/lists/*
