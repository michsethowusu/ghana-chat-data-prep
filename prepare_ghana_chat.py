#!/usr/bin/env python3
"""Process ghananlpcommunity/ghana-chat into base CSV for translation.

Extracts:
  - generated_question: first user message
  - text: all assistant responses joined by blank lines
  - source_type: from dataset 'source' column
  - source: unique_conv_id

Usage:
  python3 prepare_ghana_chat.py
"""

from pathlib import Path

import pandas as pd
from datasets import load_dataset

BASE_DIR = Path("/mnt/volume_d2wey28/projects/ghana-research-corpus")
OUTPUT_DIR = BASE_DIR / "ghana_chat_processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PARQUET = OUTPUT_DIR / "base.parquet"
OUTPUT_CSV = OUTPUT_DIR / "base.csv"


def process():
    print("Loading ghananlpcommunity/ghana-chat...")
    ds = load_dataset("ghananlpcommunity/ghana-chat", split="train")
    print(f"Loaded {len(ds)} conversations")

    rows = []
    for i in range(len(ds)):
        msgs = ds[i]["messages"]
        conv_id = ds[i]["unique_conv_id"]
        source = ds[i]["source"]

        prompt = msgs[0]["content"]

        responses = "\n\n".join(
            m["content"] for m in msgs if m["role"] == "assistant"
        )

        rows.append({
            "source_type": source,
            "source": conv_id,
            "text": responses,
            "generated_question": prompt,
        })

    df = pd.DataFrame(rows)
    df.to_parquet(OUTPUT_PARQUET, index=False)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_PARQUET}")
    print(f"Columns: {list(df.columns)}")

    # Stats
    print(f"\nText lengths:")
    print(f"  Avg: {df['text'].str.len().mean():.0f} chars")
    print(f"  Median: {df['text'].str.len().median():.0f}")
    print(f"  95th: {df['text'].str.len().quantile(0.95):.0f}")
    print(f"\nPrompt lengths:")
    print(f"  Avg: {df['generated_question'].str.len().mean():.0f} chars")
    print(f"  Median: {df['generated_question'].str.len().median():.0f}")
    print(f"  95th: {df['generated_question'].str.len().quantile(0.95):.0f}")


if __name__ == "__main__":
    process()
