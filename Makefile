.PHONY: install install-train data eval onnx serve serve-torch docker lint test

install:
	pip install -e ".[ml,serve,dev]"

# CPU-only torch (the default PyPI wheel pulls several GB of CUDA libraries)
install-train: install
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[train,serve]"

# Download the dataset (pinned revision, checksum-verified), split it, write reports/data_quality.json
data:
	python -m safegate.data prepare

eval:
	python -m safegate.evaluate rules length tfidf --table

# Export the trained model to ONNX and int8 (needs torch and models/lora-small-greet31-inddc-rt-s13)
onnx:
	pip install -e ".[onnx]"
	python -m safegate.onnx_export models/lora-small-greet31-inddc-rt-s13

# Gateway with the int8 model (the final choice; onnxruntime only). Run make onnx first.
serve:
	uvicorn safegate.gateway:app --port 8000

# Gateway with the PyTorch checkpoint instead
serve-torch:
	SAFEGATE_ONNX= uvicorn safegate.gateway:app --port 8000

# Container with the int8 model mounted read-only (see Dockerfile)
docker:
	docker build -t safegate .
	docker run --rm -p 8000:8000 -v $(PWD)/models:/app/models:ro safegate

lint:
	ruff check .

test:
	python -m pytest
