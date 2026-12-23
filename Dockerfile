FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -e .

RUN distillnet-train --n-episodes 50 --slots-per-episode 60

EXPOSE 8001
CMD ["distillnet-serve"]
