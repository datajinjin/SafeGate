.PHONY: install install-train lint test

install:
	pip install -e ".[ml,dev]"

# CPU-only torch (the default PyPI wheel pulls several GB of CUDA libraries)
install-train: install
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[train,serve]"

lint:
	ruff check .

test:
	python -m pytest
