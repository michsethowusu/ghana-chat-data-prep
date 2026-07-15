#!/usr/bin/env python3
"""Monitor, merge, clean, filter, push to HF."""

import os, sys, time, json, logging
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
log = logging.getLogger(__name__)

BASE_DIR = Path("/mnt/volume_d2wey28/projects/ghana-research-corpus")
OUTPUT_DIR = BASE_DIR / "generated_queries"
STATE_FILE = OUTPUT_DIR / "queries_state.json"
REPO_ID = "ghananlpcommunity/ghanaian-corpus-generate"
REPO_TYPE = "dataset"
POLL_INTERVAL = 30


def clean_question(text):
    try:
        if not text:
            return text
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if lines:
            text = lines[-1]
        text = text.strip()
        for q in ['"', "'", "\u201c", "\u201d", "\u2018", "\u2019"]:
            if text.startswith(q) and text.endswith(q):
                text = text[1:-1].strip()
    except Exception:
        pass
    return text


def quality_mask(df):
    """Vectorized quality filter: >=4 sentences (split on .!?), each >=6 unique alpha words."""
    import re
    texts = df["text"].astype(str)

    def check(text):
        try:
            if not isinstance(text, str) or len(text) < 50:
                return False
            parts = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
            if len(parts) < 4:
                return False
            for p in parts:
                words = re.findall(r'\b[a-zA-Z]+\b', p)
                if len(set(w.lower() for w in words)) < 6:
                    return False
            return True
        except Exception:
            return False

    return texts.apply(check)


def wait_for_completion():
    log.info("Waiting for generation to complete...")
    while True:
        if not STATE_FILE.exists():
            time.sleep(POLL_INTERVAL)
            continue
        with open(STATE_FILE) as f:
            state = json.load(f)
        done = state.get("last_idx", 0)
        total = state.get("total", 0)
        pct = 100 * done / total if total else 0
        log.info("Progress: %d / %d (%.1f%%)", done, total, pct)
        if done >= total:
            log.info("Generation complete!")
            return
        time.sleep(POLL_INTERVAL)


def merge_checkpoints():
    ckpt_files = sorted(
        OUTPUT_DIR.glob("queries_ckpt_*.parquet"),
        key=lambda p: int(p.stem.split("_")[-1])
    )
    last = ckpt_files[-1]
    log.info("Reading %s (%d files total)", last.name, len(ckpt_files))
    df = pd.read_parquet(last)
    log.info("Loaded %d rows", len(df))
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    log.info("After dedup: %d rows", len(df))
    return df


def push_to_hub(df):
    api = HfApi()

    log.info("Cleaning generated_question...")
    df["generated_question"] = df["generated_question"].apply(clean_question)
    df = df[df["generated_question"].str.len() > 0].reset_index(drop=True)

    log.info("Quality filter...")
    before = len(df)
    df = df[quality_mask(df)].reset_index(drop=True)
    log.info("Kept %d / %d", len(df), before)

    api.create_repo(repo_id=REPO_ID, repo_type=REPO_TYPE, exist_ok=True)

    parquet_path = OUTPUT_DIR / "queries_final.parquet"
    log.info("Saving %s", parquet_path)
    df.to_parquet(parquet_path, index=False)

    log.info("Uploading parquet...")
    api.upload_file(
        path_or_fileobj=str(parquet_path),
        path_in_repo="data/train-00000-of-00001.parquet",
        repo_id=REPO_ID, repo_type=REPO_TYPE,
    )

    readme = f"""---
dataset_info:
  features:
  - name: source_type
    dtype: string
  - name: source
    dtype: string
  - name: page_range
    dtype: string
  - name: text
    dtype: string
  - name: generated_question
    dtype: string
  splits:
  - name: train
    num_examples: {len(df)}
---
# Ghanaian Corpus — Generated Content-Writer Prompts

Synthetic prompts generated from {len(df):,} corpus chunks using Qwen2.5-0.5B-Instruct.
"""
    readme_path = OUTPUT_DIR / "README.md"
    with open(readme_path, "w") as f:
        f.write(readme)

    api.upload_file(
        path_or_fileobj=str(readme_path),
        path_in_repo="README.md",
        repo_id=REPO_ID, repo_type=REPO_TYPE,
    )
    log.info("Done! https://huggingface.co/datasets/%s", REPO_ID)


if __name__ == "__main__":
    wait_for_completion()
    time.sleep(5)
    df = merge_checkpoints()
    push_to_hub(df)
