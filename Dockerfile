FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY pyproject.toml README.md /build/
COPY joint_wrmc/ /build/joint_wrmc/
COPY run_joint_wrmc.py /app/run_joint_wrmc.py
RUN python -m pip install --no-cache-dir /build && rm -rf /build \
    && mkdir -p /mnt/data/input /mnt/data/output && touch /app/config.yml \
    && python /app/run_joint_wrmc.py --version
ENTRYPOINT ["python", "/app/run_joint_wrmc.py"]
