"""Export a trained checkpoint to ONNX, quantize it to int8, and serve it with onnxruntime.

    python -m safegate.onnx_export models/lora-small-greet31-s13          # -> models/<run>/onnx/{fp32,int8}.onnx
    python -m safegate.onnx_export --compare models/lora-small-greet31-s{13,21,42}

The LoRA adapter is merged into the base weights before export (TransformerDetector already does that), so the ONNX
graph is a plain RoBERTa classifier. int8 uses onnxruntime dynamic quantization: weights of the MatMul layers are
stored as int8, activations are quantized on the fly. No calibration data is needed.

Weights are quantized per channel (one scale per output column) rather than per tensor. Measured on validation over
3 seeds: per channel keeps PR-AUC within 0.0005 of PyTorch (per tensor: 0.0016), halves the mean score difference
(0.014 vs 0.027) and flips 10-11 decisions at the PyTorch threshold instead of 18-20, for about 1 ms more per text.

--compare scores the validation split with PyTorch, ONNX fp32 and ONNX int8 and writes eval/onnx/<run>.json:
agreement with PyTorch scores, PR-AUC, recall/FPR at the PyTorch fpr@5% threshold (the gateway keeps its threshold),
the threshold re-chosen on validation for each backend, single-text latency (same method as safegate.evaluate)
and file size. The sealed test split is not touched.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

OUT_DIR = Path("eval/onnx")
OPSET = 17


def onnx_dir(checkpoint: Path) -> Path:
    return Path(checkpoint) / "onnx"


def export(checkpoint: Path) -> dict[str, Path]:
    """Write fp32.onnx and int8.onnx next to the checkpoint; returns their paths."""
    import torch

    from safegate.train import TransformerDetector

    det = TransformerDetector(checkpoint)
    model = det.model.eval()
    out = onnx_dir(checkpoint)
    out.mkdir(parents=True, exist_ok=True)
    fp32, int8 = out / "fp32.onnx", out / "int8.onnx"

    class Logits(torch.nn.Module):  # plain tensor in, plain tensor out
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    ids = torch.tensor([det.tokenizer("예시 문장입니다")["input_ids"]] * 2)
    torch.onnx.export(Logits(model), (ids, torch.ones_like(ids)), str(fp32),
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      opset_version=OPSET, dynamo=False,
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                    "logits": {0: "batch"}})
    quantize(fp32, int8)
    (out / "safegate_config.json").write_text((Path(checkpoint) / "safegate_config.json").read_text())
    det.tokenizer.save_pretrained(out)
    return {"fp32": fp32, "int8": int8}


def quantize(fp32: Path, int8: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True)


class OnnxDetector:
    """Same score() interface as TransformerDetector, backed by onnxruntime. Needs no torch at run time."""

    default_threshold = 0.5

    def __init__(self, model_path: Path, threads: int = 4, name: str | None = None):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        model_path = Path(model_path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_path.parent)
        self.cfg = json.loads((model_path.parent / "safegate_config.json").read_text())
        # lora-small-greet31-s13 + int8.onnx -> lora-small-greet31-onnx-int8-s13: the seed stays last, so result
        # tables group the three seeds, and the gateway finds this backend's own threshold in eval/results/.
        run = model_path.parent.parent.name
        tag = f"-onnx-{model_path.stem}"
        self.name = name or (re.sub(r"(-s\d+)$", tag + r"\1", run) if re.search(r"-s\d+$", run) else run + tag)

    def fit(self, texts, labels):
        return self

    def score(self, texts, batch_size: int = 1) -> list[float]:
        """One text per run by default. Dynamic int8 quantization picks the activation scale from the whole batch,
        so in a batch a text's score depends on its neighbours and their padding: on validation (seed 13) batching
        16 texts moved scores by up to 0.26 and flipped 7 attack decisions. The gateway scores one text at a time,
        so evaluation does too; then a text always gets the same score."""
        from safegate.textenc import encode

        seqs = [encode(self.tokenizer, t, self.cfg["max_len"]) for t in texts]
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))  # similar lengths together: less padding
        out = [0.0] * len(seqs)
        pad = self.tokenizer.pad_token_id
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            width = max(len(seqs[i]) for i in idx)
            ids = np.full((len(idx), width), pad, dtype=np.int64)
            mask = np.zeros((len(idx), width), dtype=np.int64)
            for row, i in enumerate(idx):
                ids[row, :len(seqs[i])] = seqs[i]
                mask[row, :len(seqs[i])] = 1
            logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
            z = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
            for row, i in enumerate(idx):
                out[i] = float(probs[row, 1])
        return out


def compare(checkpoint: Path) -> dict:
    from safegate import data, metrics
    from safegate.evaluate import LATENCY_SAMPLE, RESULTS_DIR, latency
    from safegate.train import TransformerDetector

    val = data.load_split("val")
    texts, labels = [r["text"] for r in val], [r["label"] for r in val]
    threshold = json.loads((RESULTS_DIR / f"{Path(checkpoint).name}.json").read_text())["thresholds"]["fpr@5%"]
    paths = {"fp32": onnx_dir(checkpoint) / "fp32.onnx", "int8": onnx_dir(checkpoint) / "int8.onnx"}
    if not all(p.exists() for p in paths.values()):
        paths = export(checkpoint)
    backends = {"pytorch": TransformerDetector(checkpoint),
                **{k: OnnxDetector(p) for k, p in paths.items()}}
    scores = {k: d.score(texts) for k, d in backends.items()}
    ref = np.array(scores["pytorch"])
    # PyTorch: the merged model's weights in memory (the checkpoint itself only stores the small LoRA adapter).
    sizes = {"pytorch": sum(t.numel() * t.element_size() for t in backends["pytorch"].model.state_dict().values()),
             **{k: p.stat().st_size for k, p in paths.items()}}
    result = {"checkpoint": Path(checkpoint).name, "threshold_pytorch_fpr5": threshold, "backends": {}}
    for k, s in scores.items():
        own = metrics.threshold_at_fpr(labels, s, 0.05)
        diff = np.abs(np.array(s) - ref)
        result["backends"][k] = {
            "pr_auc": metrics.average_precision(labels, s),
            "at_pytorch_threshold": metrics.at_threshold(labels, s, threshold),
            "decision_flips": int(sum((np.array(s) >= threshold) != (ref >= threshold))),
            "own_threshold_fpr5": own, "at_own_threshold": metrics.at_threshold(labels, s, own),
            "max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean()),
            "latency": latency(backends[k], texts[:LATENCY_SAMPLE]),
            "file_mb": round(sizes[k] / 2**20, 1),
        }
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="ONNX export and int8 quantization")
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--compare", action="store_true", help="also score validation with every backend")
    a = p.parse_args()
    for ckpt in a.checkpoints:
        if not a.compare:
            print(export(ckpt))
            continue
        result = compare(ckpt)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"{result['checkpoint']}.json").write_text(json.dumps(result, indent=2) + "\n")
        for k, b in result["backends"].items():
            print(f"{ckpt.name} {k}: PR-AUC {b['pr_auc']:.4f} flips {b['decision_flips']} "
                  f"p50 {b['latency']['p50_ms']:.1f} ms {b['file_mb']} MB")


if __name__ == "__main__":
    main()
