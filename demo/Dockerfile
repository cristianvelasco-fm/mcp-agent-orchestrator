FROM ghcr.io/charmbracelet/vhs:v0.10.0

RUN apt-get update --allow-releaseinfo-change \
    && apt-get install -y --no-install-recommends python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir "pydantic>=2.6"

WORKDIR /repo
