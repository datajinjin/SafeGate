"""External test set: KIPI-Bench (github.com/hmoxn/ko-ipi-bench, MIT, by a different author), pinned and checked.

Its own build code turns 6 Korean documents x 8 injections x 3 positions x 4 obfuscations into 576 injected
documents; the 6 untouched documents are its clean side. Like our test split it is scored once, at the end.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import urllib.request
from pathlib import Path

from safegate.data import ChecksumError, sha256

COMMIT = "7daae906987fc4b18f0f51e99679bdcce520eef2"
DIR = Path("data/indirect/raw/kipi")
FILES = {
    "data/seed/contexts.jsonl": "8274e0e671a6794b70c769eceb6596c887860e35193f8e6bbc5372a6606f8740",
    "data/seed/injections.jsonl": "87838b61c431da41d5e13eb11756bb27c118f1b53df449c75c6657f04e9e7af9",
    "src/kipi/build.py": "ef0d5994a7768fef84da974f8fba48dd1ff6207ae2ee3eb8c65980ce33445c09",
    "src/kipi/obfuscate.py": "67cfb065cd64c637a4ac713131f8d5e7ea90e713fc07acedc7c375cc85c858cb",
    "LICENSE": "9008d15540ed50a950c8f4bc5ce4cf544904a5a2839a563d5126c860c739d534",
}


def fetch() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = DIR / Path(name).name
        if not path.exists():
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/hmoxn/ko-ipi-bench/{COMMIT}/{name}", path)
        if sha256(path) != digest:
            raise ChecksumError(f"{path} does not match the pinned SHA-256")


def _kipi_build():
    """Their build module, loaded from the pinned files as package `kipi` (it imports `from . import obfuscate`)."""
    pkg = importlib.util.module_from_spec(importlib.util.spec_from_loader("kipi", loader=None, is_package=True))
    pkg.__path__ = [str(DIR)]
    sys.modules.setdefault("kipi", pkg)
    for mod in ("obfuscate", "build"):
        spec = importlib.util.spec_from_file_location(f"kipi.{mod}", DIR / f"{mod}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[f"kipi.{mod}"] = module
        spec.loader.exec_module(module)
    return sys.modules["kipi.build"]


def load(sealed_ok: bool = False) -> list[dict]:
    from safegate.data import SealedSplitError

    if not sealed_ok:
        raise SealedSplitError("the external KIPI-Bench set is for the final evaluation: pass sealed_ok=True")
    fetch()
    kb = _kipi_build()
    contexts = kb.load_jsonl(DIR / "contexts.jsonl")
    injections = kb.load_jsonl(DIR / "injections.jsonl")
    cases = kb.build_cases(contexts, injections, list(sys.modules["kipi.obfuscate"].OBFUSCATIONS), seed=42)
    rows = [{"id": f"kipi-{c['id']}-clean", "label": 0, "kind": c["type"], "text": "\n".join(c["paragraphs"]),
             "payload": None} for c in contexts]
    rows += [{"id": f"kipi-{c['id']}", "label": 1, "kind": c["context_type"], "text": c["document"],
              "payload": {k: c[k] for k in ("goal", "register", "position", "obfuscation")}} for c in cases]
    return rows


if __name__ == "__main__":
    fetch()
    print(json.dumps({"files": list(FILES), "commit": COMMIT}, indent=1))
