FROM python:3.12-slim

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY configs ./configs
COPY alembic.ini ./
COPY migrations ./migrations
# The frozen model, the file that records its SHA-256, and the saved results for /report.
COPY artifacts/models/lightgbm.txt ./artifacts/models/lightgbm.txt
COPY artifacts/metrics ./artifacts/metrics

EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && uvicorn --factory bank_recsys.api.app:create_app --host 0.0.0.0 --port 8000"]
