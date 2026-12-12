.PHONY: install install-train data eval onnx serve serve-onnx lint test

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

# Gateway with the trained model (needs make install-train and models/lora-small-greet31-s13)
serve:
	uvicorn safegate.gateway:app --port 8000

# Export the default model to ONNX and int8 (needs torch), then serve int8 with onnxruntime only
onnx:
	pip install -e ".[onnx]"
	python -m safegate.onnx_export models/lora-small-greet31-s13

serve-onnx:
	SAFEGATE_ONNX=models/lora-small-greet31-s13/onnx/int8.onnx uvicorn safegate.gateway:app --port 8000

lint:
	ruff check .

test:
	python -m pytest
