import argparse
import gc
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CORPUS_DIR


def _find_extracted(cs313_dir: Path, filename: str) -> Path:
    found = next(iter(sorted(cs313_dir.rglob(filename))), None)
    if found is None:
        raise FileNotFoundError(f"Could not find {filename} under {cs313_dir}")
    return found


def pack_openai3072(
    cs313_dir: Path = PROJECT_ROOT / "CS313_Result",
    output_dir: Path = CORPUS_DIR,
    block_size: int = 10000,
):
    """
    Repack precomputed 3,072-dim OpenAI embeddings (text-embedding-3-large) from CS313_Result
    for DocLibRAG into compact, zero-copy mmap-ready files ($0 API, preserves 100% original vectors):
      - docrag_openai3072_emb.pkl           (metadata only: document_uid, content, label)
      - docrag_openai3072_emb_vectors.npy   (L2-normalized float32 matrix loaded via mmap_mode='r')
      - docrag_openai3072_bm25.pkl          (BM25 dataframe)
    """
    prefix = "docrag_openai3072"
    output_dir.mkdir(parents=True, exist_ok=True)
    emb_src = _find_extracted(cs313_dir, "full_embedding_corpus.pkl")
    bm25_src = _find_extracted(cs313_dir, "full_bm25_corpus.pkl")

    emb_out = output_dir / f"{prefix}_emb.pkl"
    vec_out = output_dir / f"{prefix}_emb_vectors.npy"
    bm25_out = output_dir / f"{prefix}_bm25.pkl"

    t0 = time.perf_counter()
    print(f"[1/3] Preparing BM25 corpus from {bm25_src} ...")
    shutil.copy2(bm25_src, bm25_out)
    print(f"      Saved {bm25_out} ({bm25_out.stat().st_size / 1e6:.1f} MB)")

    print(f"[2/3] Loading {emb_src} ({emb_src.stat().st_size / 1e9:.2f} GB) — keep Chrome/other apps closed to leave RAM free ...")
    df_emb = pd.read_pickle(emb_src)
    n_rows = len(df_emb)
    vec_col = "ada_v2" if "ada_v2" in df_emb.columns else next(c for c in df_emb.columns if "embed" in c.lower())
    dim = len(df_emb[vec_col].iloc[0])
    print(f"      Loaded {n_rows:,} rows | vector col=`{vec_col}` | dim={dim}")

    meta_cols = [c for c in ("document_uid", "content", "label") if c in df_emb.columns]
    df_emb[meta_cols].reset_index(drop=True).to_pickle(emb_out)
    print(f"      Saved metadata {emb_out} ({emb_out.stat().st_size / 1e6:.1f} MB)")

    print(f"[3/3] Writing L2-normalized float32 matrix -> {vec_out} (shape=({n_rows}, {dim})) ...")
    mm = np.lib.format.open_memmap(str(vec_out), mode="w+", dtype=np.float32, shape=(n_rows, dim))
    vecs_series = df_emb[vec_col]
    for i in range(0, n_rows, block_size):
        j = min(i + block_size, n_rows)
        block = np.asarray(vecs_series.iloc[i:j].tolist(), dtype=np.float32)
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        mm[i:j] = block / norms
        mm.flush()
        print(f"      Packed {j:,}/{n_rows:,} ({j / n_rows * 100:.1f}%)", flush=True)

    del mm, vecs_series, df_emb
    gc.collect()
    elapsed = time.perf_counter() - t0
    print(
        f"DONE in {elapsed:.1f}s!\n"
        f"  - {bm25_out} ({bm25_out.stat().st_size / 1e6:.1f} MB)\n"
        f"  - {emb_out} ({emb_out.stat().st_size / 1e6:.1f} MB)\n"
        f"  - {vec_out} ({vec_out.stat().st_size / 1e9:.2f} GB, mmap-ready)"
    )


def main():
    parser = argparse.ArgumentParser(description="Repack CS313_Result DocLibRAG 3072-dim OpenAI embeddings into mmap float32 .npy ($0 API)")
    parser.add_argument("--cs313_dir", type=str, default=str(PROJECT_ROOT / "CS313_Result"))
    parser.add_argument("--output_dir", type=str, default=str(CORPUS_DIR))
    parser.add_argument("--block_size", type=int, default=10000)
    args = parser.parse_args()
    pack_openai3072(
        cs313_dir=Path(args.cs313_dir),
        output_dir=Path(args.output_dir),
        block_size=args.block_size,
    )


if __name__ == "__main__":
    main()
