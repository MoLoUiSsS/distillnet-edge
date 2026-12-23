.PHONY: install train export evaluate test lint serve

install:
	uv venv --python 3.12
	uv pip install -e ".[dev]"

train:
	uv run distillnet-train --n-episodes 80 --slots-per-episode 80

export:
	uv run distillnet-export

evaluate:
	uv run distillnet-evaluate

test:
	uv run pytest --cov=distillnet_edge --cov-report=term-missing

lint:
	uv run ruff check .
	uv run ruff format --check .

serve:
	uv run distillnet-serve
