# LocaScope on a PC (Windows + WSL2 + Docker Desktop, RTX 5090).
# The 5090 is Blackwell (sm_120): it needs CUDA >= 12.8 and torch >= 2.7. nano4 keeps torch 2.3 + cu121 (locascope_environment.yml);
# the other packages carry the same pins as there. Results computed here are compared with results computed here (the core check),
# not with nano4's: a different torch / CUDA / openslide may move the last bits of a feature.
#   docker build -t locascope-pc deploy/pc        (deploy/pc/shell.sh does it when the image is missing)
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

# libopenslide0: Ubuntu 22.04's openslide 3.4.1, the version nano4 uses; time: /usr/bin/time for the peak memory of each step;
# curl + ca-certificates: HTTPS (NodeSource below, Claude Code's API); Node.js 22 from NodeSource (Ubuntu's is too old) runs Claude Code.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libopenslide0 time rsync git curl ca-certificates \
 && curl -fsSL https://deb.nodesource.com/setup_22.x | bash - \
 && apt-get install -y --no-install-recommends nodejs \
 && rm -rf /var/lib/apt/lists/*

# Claude Code for every user (the container runs as the WSL user's uid). Its login and settings live in HOME (shell.sh keeps HOME in
# <DATA>/.pc_home), so one login serves every container. It cannot update itself inside the image: REBUILD=1 takes the newest version.
RUN npm install -g @anthropic-ai/claude-code && npm cache clean --force
ENV DISABLE_AUTOUPDATER=1

COPY requirements.txt /opt/locascope/requirements.txt
RUN pip install --no-cache-dir -r /opt/locascope/requirements.txt

# the nano4 layout: the data folder is mounted at /work/u26130998 (shell.sh), so every literal path of the programs holds
ENV LOCASCOPE_OUTPUT_ROOT=/work/u26130998 \
    HF_HOME=/work/u26130998/model_weights \
    HF_HUB_OFFLINE=1 \
    PYTHONPATH=/work/u26130998/LocaScope \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg
WORKDIR /work/u26130998/LocaScope
