"""Download the local inference runtime with pinned sizes and SHA-256 digests.

Fetches the llama.cpp Windows CUDA 12.4 server build and the Qwen3-4B-Instruct-2507
Q4_K_M weights into ./runtime. Uses only the standard library. Re-running skips
files that are already present and verified.

    python scripts/get_runtime.py            # server + model (Windows, NVIDIA GPU)
    python scripts/get_runtime.py --model    # model only (bring your own llama.cpp / Ollama)
    python scripts/get_runtime.py --nli      # NLI model for Future AGI faithfulness evals (optional)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = ROOT / "runtime"

LLAMA_TAG = "b13565"
SERVER = [
    (
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-win-cuda-12.4-x64.zip",
        407_672_675,
        "d1aa6e54e3eabce44715f04554cfa3adbfb48fc6312157c20a124794328014ee",
    ),
    (
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/cudart-llama-bin-win-cuda-12.4-x64.zip",
        391_443_627,
        "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
    ),
]
MODEL_REV = "a06e946bb6b655725eafa393f4a9745d460374c9"
MODEL = (
    f"https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/{MODEL_REV}/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    2_497_281_120,
    "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",
)

# Optional: the NLI model fi.evals uses for faithfulness. Needs `pip install -r requirements-nli.txt`.
NLI_REPO = "cross-encoder/nli-deberta-v3-base"
NLI_REV = "6c749ce3425cd33b46d187e45b92bbf96ee12ec7"
NLI_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "added_tokens.json", "spm.model"]
NLI_WEIGHTS = (737_726_552, "d8148c6d49e0a7925134294c56326c71fe0ab1dc390e37355e00c7efbb488afa")


def fetch_nli() -> None:
    """Into the Hugging Face cache, where fi.evals looks. Safetensors only, never pickle weights."""
    from huggingface_hub import HfApi, snapshot_download

    if HfApi().model_info(NLI_REPO, revision="main").sha != NLI_REV:
        raise SystemExit(f"{NLI_REPO} main moved past {NLI_REV}; check the new revision before using it")
    path = Path(snapshot_download(NLI_REPO, revision="main", allow_patterns=NLI_FILES))
    weights = path / "model.safetensors"
    size, digest = NLI_WEIGHTS
    if weights.stat().st_size != size or sha256(weights) != digest:
        raise SystemExit(f"{weights} does not match the pinned size and sha256")
    print(f"verified {NLI_REPO}@{NLI_REV[:8]} in {path}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, size: int, digest: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size and sha256(dest) == digest:
        print(f"ok      {dest.name}")
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"fetch   {dest.name} ({size / 1e6:,.0f} MB)")
    req = urllib.request.Request(url, headers={"User-Agent": "tourscope-sync-setup"})
    with urllib.request.urlopen(req, timeout=60) as r, part.open("wb") as out:
        done = 0
        step = max(size // 20, 1)
        mark = step
        while chunk := r.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if done >= mark:
                print(f"        {done * 100 // size:3d}%", flush=True)
                mark += step
    if part.stat().st_size != size:
        raise SystemExit(f"size mismatch for {dest.name}: {part.stat().st_size} != {size}")
    got = sha256(part)
    if got != digest:
        part.unlink()
        raise SystemExit(f"sha256 mismatch for {dest.name}: {got}")
    part.replace(dest)
    print(f"verified {dest.name}")
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="store_true", help="download the model only")
    ap.add_argument("--nli", action="store_true", help="download only the NLI model for faithfulness evals")
    args = ap.parse_args()

    if args.nli:
        fetch_nli()
        return

    if not args.model:
        if sys.platform != "win32":
            raise SystemExit("The pinned server build is for Windows x64. Use --model and your own llama.cpp or Ollama.")
        server_dir = RUNTIME / f"llama.cpp-{LLAMA_TAG}"
        for url, size, digest in SERVER:
            z = fetch(url, size, digest, RUNTIME / "downloads" / url.rsplit("/", 1)[1])
            with zipfile.ZipFile(z) as zf:
                zf.extractall(server_dir)
        print(f"server  {server_dir / 'llama-server.exe'}")

    url, size, digest = MODEL
    fetch(url, size, digest, RUNTIME / "models" / url.rsplit("/", 1)[1])


if __name__ == "__main__":
    main()
