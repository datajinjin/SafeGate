.PHONY: install install-train data eval lint test

install:
	pip install -e ".[ml,dev]"

# CPU-only torch (the default PyPI wheel pulls several GB of CUDA libraries)
install-train: install
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[train,serve]"

# Download the dataset (pinned revision, checksum-verified), split it, write reports/data_quality.json
data:
	python -m safegate.data prepare

eval:
	python -m safegate.evaluate rules length tfidf --table

lint:
	ruff check .

test:
	python -m pytest
