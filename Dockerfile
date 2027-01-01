# Robo-DM (ICRA 2025): sizes of Open X-Embodiment episodes in the Robo-DM container.
#   docker build -t robodm:demo .
#   docker run --rm --init robodm:demo          (one 65 MB shard; about 11 min, AV1 is slow)
#   docker run --rm --init -v <data>:/work -e DATASET=nyu_door_opening_surprising_effectiveness \
#          -e STEP=8 -e AV1_STEP=8 robodm:demo
#     STEP: download every n-th of the 64 train shards; AV1_STEP: AV1 on every n-th of those;
#     WORKERS: parallel conversions (default 2). <data> must be writable by uid 1001.
#   docker run --rm --init robodm:demo python -m pytest tests \
#          -m "not benchmark" --continue-on-collection-errors
# The demo prints FAIL: the sizes agree with the paper, but the "lossless" mode is not bit-exact.
# Two versions of the code are inside: the current one (robodm, PyAV >= 14) and the one that the
# README names for the paper (commit 5bbb8b, package fog_x, PyAV 12.3) in /opt/icra.
FROM python:3.10-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "torch==2.4.1+cpu" "numpy==1.26.4" \
        --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "numpy==1.26.4" tensorflow-cpu==2.17.1 tensorflow-datasets==4.9.7 \
        "importlib_resources" "h5py==3.11.0" "opencv-python==4.10.0.84" "tqdm" "psutil" \
        "ray[data]==2.40.0" "av==14.2.0" "pandas==2.2.3" "pyarrow==17.0.0" requests \
        pytest==8.3.4 pytest-benchmark==5.1.0 "datasets==3.2.0"

# tensorflow-metadata must match protobuf 4 of these versions; Pillow is needed by the tests of robodm.agent.
RUN pip install --no-cache-dir tensorflow-metadata==1.15.0 pillow==11.0.0

RUN git clone -q https://github.com/BerkeleyAutomation/robodm.git /opt/icra/src \
    && git -C /opt/icra/src checkout -q 5bbb8bd \
    && python -m venv --system-site-packages /opt/icra/venv \
    && /opt/icra/venv/bin/pip install --no-cache-dir av==12.3.0 smart_open pillow

WORKDIR /app
COPY pyproject.toml README.md LICENSE pytest.ini ./
COPY robodm robodm
COPY examples examples
COPY tests tests
RUN pip install --no-cache-dir --no-deps -e .
COPY docker docker

RUN useradd -m -u 1001 runner && mkdir -p /work && chown -R runner /work /app
ENV WORK=/work TF_CPP_MIN_LOG_LEVEL=3 CUDA_VISIBLE_DEVICES=-1 PYTHONUNBUFFERED=1
USER runner
CMD ["bash", "docker/run_demo.sh"]
