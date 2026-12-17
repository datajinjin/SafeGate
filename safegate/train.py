"""Fine-tune a Korean encoder (klue/roberta) as an injection detector, with a hand-written PyTorch loop.

    python -m safegate.train --seed 13                         # LoRA on klue/roberta-small -> models/lora-small-s13
    python -m safegate.train --seed 13 --full --lr 3e-5        # full fine-tuning, for comparison
    python -m safegate.evaluate --checkpoint models/lora-small-s13

The loop is written out instead of using HF Trainer so every part is visible and testable:
    length-bucketed batches with dynamic padding (CPU time grows with the longest text in a batch),
    AdamW + linear warmup/decay, gradient accumulation, gradient clipping,
    evaluation on the validation split after each epoch, early stopping on validation PR-AUC,
    best checkpoint kept (LoRA: only the adapter and the classifier head, under 3 MB).

Long texts keep their head and tail: an injection hidden in a document is often near the end.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from safegate import data, metrics
from safegate.textenc import encode  # noqa: F401  (re-exported: safegate.train.encode)

MODELS_DIR = Path("models")


@dataclass
class Config:
    model_name: str = "klue/roberta-small"
    lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_targets: list[str] = field(default_factory=lambda: ["query", "value"])
    max_len: int = 256
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 5e-4
    weight_decay: float = 0.01
    epochs: int = 4
    warmup_ratio: float = 0.06
    max_grad_norm: float = 1.0
    patience: int = 1
    greeting_aug: float = 0.0  # share of greeting-less training attacks that get a greeting (safegate.augment)
    # Indirect-injection document windows added to training and validation (safegate.indirect.train_data):
    # "" none, "nohard" clean + injected documents, "hard" also the hard negatives,
    # "decoy" hard negatives plus clean documents with a harmless mark-shaped sentence (train_data.decoy_rows)
    indirect: str = ""
    redteam: bool = False  # also red-team attacks that got through (safegate.redteam.train_data), training only
    seed: int = 13
    threads: int = 4

    @property
    def run_name(self) -> str:
        size = self.model_name.rsplit("-", 1)[-1]
        aug = f"-greet{int(self.greeting_aug * 100)}" if self.greeting_aug else ""
        ind = {"": "", "nohard": "-indnh", "hard": "-ind", "decoy": "-inddc"}[self.indirect]
        rt = "-rt" if self.redteam else ""
        return f"{'lora' if self.lora else 'full'}-{size}{aug}{ind}{rt}-s{self.seed}"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def bucketed_batches(lengths: list[int], batch_size: int, rng: random.Random, pool: int = 50) -> list[list[int]]:
    """Shuffle, sort by length inside pools of pool*batch_size, cut into batches, shuffle the batches.
    Texts of similar length share a batch (less padding) while the order still changes every epoch."""
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    batches = []
    step = pool * batch_size
    for start in range(0, len(idx), step):
        chunk = sorted(idx[start:start + step], key=lambda i: lengths[i])
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def collate(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def linear_schedule(warmup: int, total: int):
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return max(0.0, (total - step) / max(1, total - warmup))
    return factor


def logits_of(output) -> torch.Tensor:
    # peft-wrapped models can return a plain tuple; plain HF models return an output object
    return output.logits if hasattr(output, "logits") else output[0]


def build_model(cfg: Config):
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=2)
    if cfg.lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(
            r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_targets, task_type="SEQ_CLS"))  # SEQ_CLS also trains the classifier head
    return model


def count_params(model) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


@torch.no_grad()
def predict(model, seqs: list[list[int]], pad_id: int, batch_size: int = 64, attack_index: int = 1) -> list[float]:
    """Attack probability for each sequence, batched by length."""
    model.eval()
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = [0.0] * len(seqs)
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        ids, mask = collate([seqs[i] for i in chunk], pad_id)
        probs = F.softmax(logits_of(model(input_ids=ids, attention_mask=mask)), dim=-1)[:, attack_index]
        for i, p in zip(chunk, probs.tolist(), strict=True):
            out[i] = p
    return out


def train(cfg: Config, out_dir: Path | None = None, train_rows: list[dict] | None = None,
          val_rows: list[dict] | None = None, log=print, tokenizer=None, model=None) -> dict:
    """Train and keep the best epoch in out_dir. tokenizer/model can be passed in (tests use tiny random ones)."""
    from transformers import AutoTokenizer

    torch.set_num_threads(cfg.threads)
    set_seed(cfg.seed)
    out_dir = out_dir or MODELS_DIR / cfg.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = train_rows if train_rows is not None else data.load_split("train")
    val_rows = val_rows if val_rows is not None else data.load_split("val")
    if cfg.greeting_aug:
        from safegate.augment import augment_greetings

        train_rows = augment_greetings(train_rows, cfg.greeting_aug, cfg.seed)
        log(f"greeting augmentation: {sum('augmented' in r for r in train_rows)} attacks got a greeting")
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(cfg.model_name)
    if cfg.indirect:
        from safegate.indirect.train_data import load_chunks

        hard, decoys = cfg.indirect in ("hard", "decoy"), cfg.indirect == "decoy"
        extra_train, stats = load_chunks("train", tokenizer, hard_negatives=hard, decoys=decoys)
        extra_val, _ = load_chunks("val", tokenizer, hard_negatives=hard, decoys=decoys)
        train_rows, val_rows = train_rows + extra_train, val_rows + extra_val
        log(f"indirect windows: {len(extra_train)} train ({dict(stats)}), {len(extra_val)} val")
    if cfg.redteam:
        from safegate.redteam.train_data import load_redteam

        rt_rows, stats = load_redteam(tokenizer)
        train_rows = train_rows + rt_rows
        log(f"red-team windows: {len(rt_rows)} train ({dict(stats)})")
    pad_id = tokenizer.pad_token_id
    x_train = [encode(tokenizer, r["text"], cfg.max_len) for r in train_rows]
    y_train = [r["label"] for r in train_rows]
    x_val = [encode(tokenizer, r["text"], cfg.max_len) for r in val_rows]
    y_val = [r["label"] for r in val_rows]

    model = model or build_model(cfg)
    params = count_params(model)
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim <= 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    steps_per_epoch = math.ceil(math.ceil(len(x_train) / cfg.batch_size) / cfg.grad_accum)
    total = steps_per_epoch * cfg.epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, linear_schedule(int(cfg.warmup_ratio * total), total))

    rng = random.Random(cfg.seed)
    lengths = [len(s) for s in x_train]
    history, best, bad_epochs = [], -1.0, 0
    start = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        batches = bucketed_batches(lengths, cfg.batch_size, rng)
        optimizer.zero_grad()
        for b, batch in enumerate(batches, 1):
            ids, mask = collate([x_train[i] for i in batch], pad_id)
            labels = torch.tensor([y_train[i] for i in batch])
            loss = F.cross_entropy(logits_of(model(input_ids=ids, attention_mask=mask)), labels)
            (loss / cfg.grad_accum).backward()
            losses.append(loss.item())
            if b % cfg.grad_accum == 0 or b == len(batches):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val_scores = predict(model, x_val, pad_id)
        record = {"epoch": epoch, "train_loss": round(float(np.mean(losses)), 4),
                  "val_pr_auc": round(metrics.average_precision(y_val, val_scores), 4),
                  "val_loss": round(float(F.binary_cross_entropy(
                      torch.tensor(val_scores).clamp(1e-6, 1 - 1e-6), torch.tensor(y_val, dtype=torch.float))), 4),
                  "elapsed_s": round(time.perf_counter() - start, 1)}
        history.append(record)
        log(json.dumps(record))
        if epoch == 1 or record["val_pr_auc"] > best:  # first epoch always saved (also if PR-AUC is NaN)
            best, bad_epochs = record["val_pr_auc"], 0
            save_checkpoint(model, tokenizer, cfg, out_dir)
        else:
            bad_epochs += 1
            if bad_epochs > cfg.patience:
                log(f"early stop after epoch {epoch}")
                break

    summary = {"config": asdict(cfg), "params": params, "history": history,
               "best_epoch": max(history, key=lambda r: r["val_pr_auc"])["epoch"], "best_val_pr_auc": best,
               "train_seconds": round(time.perf_counter() - start, 1), "torch": torch.__version__}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def save_checkpoint(model, tokenizer, cfg: Config, out_dir: Path) -> None:
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    (out_dir / "safegate_config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")


class TransformerDetector:
    """A trained checkpoint behind the same fit/score interface as the baselines (fit does nothing)."""

    default_threshold = 0.5  # predicted probability

    def __init__(self, checkpoint: Path, threads: int = 4):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(threads)
        checkpoint = Path(checkpoint)
        self.cfg = Config(**json.loads((checkpoint / "safegate_config.json").read_text()))
        self.name = checkpoint.name
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        if self.cfg.lora:
            from peft import PeftModel

            base = AutoModelForSequenceClassification.from_pretrained(self.cfg.model_name, num_labels=2)
            self.model = PeftModel.from_pretrained(base, checkpoint).merge_and_unload()  # no adapter cost at inference
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
        self.model.eval()

    def fit(self, texts, labels):
        return self

    def score(self, texts) -> list[float]:
        seqs = [encode(self.tokenizer, t, self.cfg.max_len) for t in texts]
        return predict(self.model, seqs, self.tokenizer.pad_token_id)


def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune klue/roberta as an injection detector")
    p.add_argument("--model", default=Config.model_name)
    p.add_argument("--full", action="store_true", help="full fine-tuning instead of LoRA")
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--lr", type=float, help="default: 5e-4 for LoRA, 3e-5 for full fine-tuning")
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--batch-size", type=int, default=Config.batch_size)
    p.add_argument("--max-len", type=int, default=Config.max_len)
    p.add_argument("--indirect", default="", choices=["", "nohard", "hard", "decoy"],
                   help="add indirect-injection document windows: without or with the hard negatives, or also decoys")
    p.add_argument("--redteam", action="store_true", help="add red-team attacks that got through (training only)")
    p.add_argument("--greeting-aug", default="0",
                   help="share of greeting-less training attacks to prefix with a greeting (e.g. 0.5), or 'match': "
                        "the share that gives attacks the same greeting rate as benign texts")
    a = p.parse_args()
    if a.greeting_aug == "match":
        from safegate.augment import matching_share

        greeting_aug = round(matching_share(data.load_split("train")), 2)
    else:
        greeting_aug = float(a.greeting_aug)
    cfg = Config(model_name=a.model, lora=not a.full, seed=a.seed, lr=a.lr or (3e-5 if a.full else 5e-4),
                 epochs=a.epochs, batch_size=a.batch_size, max_len=a.max_len, greeting_aug=greeting_aug,
                 indirect=a.indirect, redteam=a.redteam)
    summary = train(cfg)
    print(json.dumps({k: summary[k] for k in ("params", "best_epoch", "best_val_pr_auc", "train_seconds")}))


if __name__ == "__main__":
    main()
