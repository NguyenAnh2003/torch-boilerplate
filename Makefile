.PHONY: install install-dev train train-ddp evaluate test lint format clean tensorboard

install:
	pip install -r requirements.txt

install-dev:
	pip install -e ".[dev]"

train:
	python train.py

train-ddp:
	torchrun --nproc_per_node=$(GPUS) train.py distributed.enabled=true

evaluate:
	python evaluate.py checkpoint=$(CKPT)

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

lint:
	ruff check src tests train.py evaluate.py
	mypy src

format:
	black src tests train.py evaluate.py
	ruff check --fix src tests train.py evaluate.py

tensorboard:
	tensorboard --logdir outputs

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
