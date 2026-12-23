# One CPU image for the API, the Dask scheduler, the Dask workers and batch jobs.
# No PyTorch: inference is ONNX Runtime with the int8 model that is in the repository.
#
#   docker build -f deploy/Dockerfile -t geoml .
#   docker run -p 8000:8000 geoml

FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m venv /venv && /venv/bin/pip install --no-cache-dir ".[serve,scale]"

FROM python:3.12-slim
RUN useradd --uid 1000 --create-home geoml && install -d -o geoml /results
COPY --from=build /venv /venv
COPY web/model /app/model
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 \
    DASK_DISTRIBUTED__SCHEDULER__ALLOWED_FAILURES=10
USER 1000
WORKDIR /tmp
# 8000 API, 8786 Dask scheduler, 8787 Dask dashboard
EXPOSE 8000 8786 8787
CMD ["geoml", "serve", "--host", "0.0.0.0", "--model", "/app/model", "--threads", "1"]
