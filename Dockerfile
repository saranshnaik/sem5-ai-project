# Jupyter environment for the Tiny-NeRF notebook (AIProjNew.ipynb). CPU-only.
# The notebook and the dataset are mounted, never baked in. Mount the dataset at the exact path the
# notebook uses: /content/my_dataset/28ecfec9d0854d27a02866f870b8a7ba
FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements-docker.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements-docker.txt

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34 AS runtime
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app \
    && mkdir -p /home/app/work /content/my_dataset \
    && chown -R app:app /home/app /content
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /home/app/work
USER app
EXPOSE 8888
# Set JUPYTER_TOKEN (e.g. -e JUPYTER_TOKEN=...) to choose the login token; otherwise Jupyter prints a random one.
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/home/app/work"]
