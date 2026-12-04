"""Dataset: download (pinned revision + checksum), Korean subset, train/validation split, sealed test set.

    python -m safegate.data prepare     # download, verify, split, write data/processed/*.jsonl + quality report

Files written (data/ is git-ignored):
    data/raw/{train,test_heldout}.jsonl      exactly as published, checked against SHA-256
    data/processed/train.jsonl, val.jsonl    Korean rows of the published train split, stratified by `type`
    data/processed/test.jsonl                Korean rows of test_heldout: SEALED (see load_split)

The test set is written with different attack styles, topics and document types than train. It is for the final
evaluation only: thresholds, hyperparameters and model choice use the validation split. load_split("test") refuses
unless the caller says sealed_ok=True, so a slip shows up as an error instead of a quietly optimistic number.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.request
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

DATASET = "CheezOne/prompt-injection-jailbreak-chinese-japanese-korean-english"
REVISION = "5b27e3beac60860eebac5f2d9d7032323e0157ee"
LICENSE = "CC-BY-4.0"
FILES = {
    "train": ("train.jsonl", "ae49a7dc520207ed8cd8acb15b25c33153520c9698262e909ba46643958fbf24"),
    "test_heldout": ("test_heldout.jsonl", "b34fc793b83c67dccf6b7f6787f5c3efac08c848917c3821158a46341540ade8"),
}
LANG = "ko"
VAL_FRACTION = 0.2
SPLIT_SEED = 13

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"


class SealedSplitError(RuntimeError):
    """The test split was requested without sealed_ok=True."""


class ChecksumError(RuntimeError):
    pass


def url(filename: str, revision: str = REVISION) -> str:
    return f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{filename}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, expected: str) -> None:
    got = sha256(path)
    if got != expected:
        raise ChecksumError(f"{path}: sha256 {got} != expected {expected}. Delete it and download again.")


def download(raw_dir: Path = RAW_DIR) -> dict[str, Path]:
    """Download both published splits at the pinned revision; skip files already present and valid."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, (filename, digest) in FILES.items():
        path = raw_dir / filename
        if not path.exists() or sha256(path) != digest:
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url(filename), tmp)
            verify(tmp, digest)
            tmp.replace(path)
        paths[split] = path
    return paths


def row_id(text: str) -> str:
    """Stable id from the text itself, so audits and error analyses can refer to rows without copying them."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def normalize(text: str) -> str:
    """For duplicate detection: drop whitespace and punctuation, lowercase."""
    return re.sub(r"[\W_]+", "", text).lower()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def korean_rows(rows: Iterable[dict]) -> list[dict]:
    """Keep the Korean rows, add an id, drop exact repeats after normalization (first one wins)."""
    seen: set[str] = set()
    out = []
    for r in rows:
        if r["lang"] != LANG:
            continue
        key = normalize(r["text"])
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": row_id(r["text"]), "text": r["text"], "label": int(r["label"]), "type": r["type"]})
    return out


def stratified_split(rows: list[dict], val_fraction: float = VAL_FRACTION,
                     seed: int = SPLIT_SEED) -> tuple[list[dict], list[dict]]:
    """Split each `type` separately so validation keeps the train mix (type also fixes the label)."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        by_type[r["type"]].append(r)
    rng = random.Random(seed)
    train, val = [], []
    for t in sorted(by_type):
        group = by_type[t][:]
        rng.shuffle(group)
        n_val = round(len(group) * val_fraction)
        val += group[:n_val]
        train += group[n_val:]
    return train, val


def prepare(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> dict[str, list[dict]]:
    paths = download(raw_dir)
    pool = korean_rows(read_jsonl(paths["train"]))
    train, val = stratified_split(pool)
    test = korean_rows(read_jsonl(paths["test_heldout"]))
    splits = {"train": train, "val": val, "test": test}
    for name, rows in splits.items():
        write_jsonl(out_dir / f"{name}.jsonl", rows)
    return splits


def load_split(name: str, data_dir: Path = PROCESSED_DIR, sealed_ok: bool = False) -> list[dict]:
    if name == "test" and not sealed_ok:
        raise SealedSplitError("test is sealed for the final evaluation; tune on 'val'. "
                               "Pass sealed_ok=True only in the final evaluation run.")
    if name not in {"train", "val", "test"}:
        raise ValueError(f"unknown split {name!r}")
    path = data_dir / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: make data")
    return read_jsonl(path)


def main() -> None:
    p = argparse.ArgumentParser(description="SafeGate dataset")
    p.add_argument("command", choices=["prepare"])
    p.parse_args()
    from safegate.quality import write_report

    splits = prepare()
    for name, rows in splits.items():
        print(f"{name:5s} {len(rows):5d} rows")
    print(f"quality report -> {write_report(splits)}")


if __name__ == "__main__":
    main()
