import argparse
import io
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import CONFIG, CORPUS_DIR
from utils import tokenize_text

TABLE_MARKER_RE = re.compile(r"^##\s*Table\s*\d+\s*##$", flags=re.IGNORECASE)


def load_hrcl_bm25_source(cs313_dir: Path) -> pd.DataFrame:
    """Load DocLibRAG full_bm25_corpus.pkl from extracted HRCL_Corpus_Full/ or .zip fallback."""
    for p in cs313_dir.rglob("full_bm25_corpus.pkl"):
        if "tatqa" not in str(p).lower():
            print(f"[1/3] Reading extracted {p} ...")
            return pd.read_pickle(p)
    zp = next(cs313_dir.rglob("HRCL_Corpus_Full.zip"), None)
    if zp is None:
        raise FileNotFoundError(f"Neither extracted full_bm25_corpus.pkl nor HRCL_Corpus_Full.zip found under {cs313_dir}")
    print(f"[1/3] Reading full_bm25_corpus.pkl from {zp} ...")
    with zipfile.ZipFile(zp, "r") as zf:
        with zf.open("full_bm25_corpus.pkl") as f:
            return pd.read_pickle(io.BytesIO(f.read()))


def clean_corpus_df(df: pd.DataFrame, min_words: int = 5) -> pd.DataFrame:
    """Keep all H-RCL Table rows and clean narrative paragraphs (drop table markers & <min_words noise)."""
    labels = df["label"].astype(str)
    contents = df["content"].fillna("").astype(str).str.strip()
    is_table = labels.str.startswith("Table")
    is_marker = contents.str.match(TABLE_MARKER_RE)
    word_ok = contents.str.split().str.len() >= min_words
    keep = (contents != "") & (is_table | (~is_marker & word_ok))
    cleaned = df.loc[keep, ["document_uid", "content", "label"]].reset_index(drop=True)
    return cleaned


def convert_full_corpus(
    cs313_dir: Path = PROJECT_ROOT / "CS313_Result",
    output_dir: Path = CORPUS_DIR,
    embedding_model: str = CONFIG["embedding_model"],
    batch_size: int = 128,
    block_size: int = 10000,
):
    """
    Build compact 2,178-doc local corpora from CS313_Result/HRCL_Corpus_Full.zip ($0 LLM / $0 OpenAI API).
    Reads only full_bm25_corpus.pkl (~69 MB) so peak RAM stays well under 1 GB even on 16 GB laptops.
    Outputs:
      - docrag_full_bm25.pkl          (BM25 index metadata + tokenized_content)
      - docrag_full_emb.pkl           (lightweight metadata without giant list column)
      - docrag_full_emb_vectors.npy   (L2-normalized float32 matrix loaded by Retriever)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    bm25_out = output_dir / "docrag_full_bm25.pkl"
    emb_out = output_dir / "docrag_full_emb.pkl"
    vec_out = output_dir / "docrag_full_emb_vectors.npy"
    ckpt_vec = output_dir / "docrag_full_emb_vectors.part.npy"
    ckpt_done = output_dir / "docrag_full_emb_vectors.done.txt"

    raw_df = load_hrcl_bm25_source(cs313_dir)

    df_clean = clean_corpus_df(raw_df, min_words=5)
    n_rows = len(df_clean)
    n_docs = df_clean["document_uid"].nunique()
    print(f"      Cleaned {len(raw_df):,} -> {n_rows:,} chunks across {n_docs:,} unique documents.")

    if not bm25_out.exists():
        print(f"[2/3] Writing BM25 corpus -> {bm25_out} ...")
        df_bm25 = df_clean.copy()
        df_bm25["tokenized_content"] = df_bm25["content"].apply(tokenize_text)
        df_bm25.to_pickle(bm25_out)
        del df_bm25
    else:
        print(f"[2/3] BM25 corpus already exists: {bm25_out}")

    if not emb_out.exists():
        df_clean.to_pickle(emb_out)

    if vec_out.exists():
        mat = np.load(vec_out, mmap_mode="r")
        if mat.shape[0] == n_rows:
            print(f"[3/3] Vector matrix already complete: {vec_out} {mat.shape}")
            return

    from sentence_transformers import SentenceTransformer

    print(f"[3/3] Encoding {n_rows:,} chunks locally with `{embedding_model}` (resumable blocks of {block_size:,}) ...")
    model = SentenceTransformer(embedding_model)
    dim = model.get_sentence_embedding_dimension()

    start_idx = 0
    if ckpt_vec.exists() and ckpt_done.exists():
        done_n = int(ckpt_done.read_text(encoding="utf-8").strip() or "0")
        existing = np.load(ckpt_vec, mmap_mode="r")
        if existing.shape == (n_rows, dim) and 0 < done_n <= n_rows:
            start_idx = done_n
            print(f"      Resuming from chunk {start_idx:,}/{n_rows:,} ...")

    if start_idx == 0:
        mm = np.lib.format.open_memmap(str(ckpt_vec), mode="w+", dtype=np.float32, shape=(n_rows, dim))
    else:
        mm = np.lib.format.open_memmap(str(ckpt_vec), mode="r+", dtype=np.float32, shape=(n_rows, dim))

    texts = df_clean["content"].tolist()
    t0 = time.perf_counter()
    for i in range(start_idx, n_rows, block_size):
        j = min(i + block_size, n_rows)
        vecs = model.encode(
            texts[i:j],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        mm[i:j] = np.asarray(vecs, dtype=np.float32)
        mm.flush()
        ckpt_done.write_text(str(j), encoding="utf-8")
        elapsed = time.perf_counter() - t0
        done_this_run = j - start_idx
        rate = done_this_run / max(elapsed, 1e-6)
        eta_min = (n_rows - j) / max(rate, 1e-6) / 60.0
        print(f"      Encoded {j:,}/{n_rows:,} ({j/n_rows*100:.1f}%) | {rate:.0f} chunks/s | ETA {eta_min:.1f} min", flush=True)

    del mm
    ckpt_vec.replace(vec_out)
    if ckpt_done.exists():
        ckpt_done.unlink()
    print(f"DONE! Saved full 2,178-doc local corpus:\n  - {bm25_out}\n  - {emb_out}\n  - {vec_out}")


def main():
    parser = argparse.ArgumentParser(description="Convert CS313_Result HRCL_Corpus_Full.zip to lightweight local e5-small corpus ($0 API)")
    parser.add_argument("--cs313_dir", type=str, default=str(PROJECT_ROOT / "CS313_Result"))
    parser.add_argument("--output_dir", type=str, default=str(CORPUS_DIR))
    parser.add_argument("--embedding_model", type=str, default=CONFIG["embedding_model"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--block_size", type=int, default=10000)
    args = parser.parse_args()
    convert_full_corpus(
        cs313_dir=Path(args.cs313_dir),
        output_dir=Path(args.output_dir),
        embedding_model=args.embedding_model,
        batch_size=args.batch_size,
        block_size=args.block_size,
    )


if __name__ == "__main__":
    main()
