#!/usr/bin/env python3
"""Translate ghana-chat to Twi and Ewe using NLLB-3.3B (CTranslate2 INT8).

Direct translation via CTranslate2 for optimal speed.

Usage:
  nohup python3 translate_nllb.py > translate_nllb.log 2>&1 &
"""

import json
import time
from pathlib import Path

import ctranslate2
import pandas as pd
import transformers

# === CONFIG ===
BASE_DIR = Path("/mnt/volume_d2wey28/projects/ghana-research-corpus")
INPUT_PARQUET = BASE_DIR / "ghana_chat_processed" / "base.parquet"
OUTPUT_DIR = BASE_DIR / "ghana_chat_processed" / "translations_nllb"
MODEL_DIR = BASE_DIR / "models" / "nllb-3.3B-ct2"

BATCH_SIZE = 256
MAX_SRC_LEN = 512  # truncate source longer than this tokens
CHECKPOINT_EVERY = 2000

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TASKS = [
    ("text", "text_twi", "twi_Latn"),
    ("generated_question", "generated_question_twi", "twi_Latn"),
    ("text", "text_ewe", "ewe_Latn"),
    ("generated_question", "generated_question_ewe", "ewe_Latn"),
]


def load_df() -> pd.DataFrame:
    df = pd.read_parquet(INPUT_PARQUET)
    print(f"Loaded {len(df)} rows from {INPUT_PARQUET}")
    for _, tgt_col, _ in TASKS:
        if tgt_col not in df.columns:
            df[tgt_col] = None
    return df


def get_todo(df: pd.DataFrame, tgt_col: str) -> list:
    done = df[tgt_col].notna() & (df[tgt_col].astype(str).str.strip() != "")
    return [i for i in range(len(df)) if not done.iloc[i]]


def main():
    print("=" * 60)
    print("NLLB-3.3B CT2 INT8: EN → Twi, Ewe")
    print(f"Input  : {INPUT_PARQUET}")
    print(f"Model  : {MODEL_DIR}")
    print(f"Batch  : {BATCH_SIZE}")
    print(f"Tasks  : {len(TASKS)} column pairs")
    print("=" * 60)

    df = load_df()

    # Download CT2 model if not present
    if not (MODEL_DIR / "model.bin").exists():
        print(f"\nDownloading CT2 model to {MODEL_DIR}...")
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id="nicsap/NLLB-3.3B-int8",
            allow_patterns="nllb_3.3B_ct2/*",
            local_dir=MODEL_DIR,
            local_dir_use_symlinks=False,
        )
        # Move files up one level
        subdir = MODEL_DIR / "nllb_3.3B_ct2"
        if subdir.exists():
            for f in subdir.iterdir():
                f.rename(MODEL_DIR / f.name)
            subdir.rmdir()
        print("  Model downloaded")

    print(f"\nLoading tokenizer...")
    t_load = time.time()
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "facebook/nllb-200-3.3B", src_lang="eng_Latn"
    )

    print(f"Loading CT2 translator (INT8)...")
    translator = ctranslate2.Translator(
        str(MODEL_DIR),
        device="cuda",
        compute_type="int8",
    )
    print(f"  Loaded in {(time.time()-t_load)/60:.1f} min")

    t_start = time.time()
    for src_col, tgt_col, lang_code in TASKS:
        t_t0 = time.time()
        print(f"\n--- {src_col} → {tgt_col} ({lang_code}) ---")

        todo = get_todo(df, tgt_col)
        if not todo:
            print(f"  Already complete, skipping")
            continue

        # Sort by source length for efficient batching
        todo_sorted = sorted(todo, key=lambda i: len(str(df.at[i, src_col])))
        total = len(todo_sorted)
        print(f"  Translating {total} rows")

        done = 0
        for start in range(0, total, BATCH_SIZE):
            batch_indices = todo_sorted[start:start + BATCH_SIZE]
            texts = [str(df.at[i, src_col]) for i in batch_indices]

            # Tokenize: text → token IDs → token strings (CT2 format)
            batch_tokens = []
            for t in texts:
                ids = tokenizer.encode(t)[:MAX_SRC_LEN]
                tokens = tokenizer.convert_ids_to_tokens(ids)
                batch_tokens.append(tokens)

            results = translator.translate_batch(
                batch_tokens,
                target_prefix=[lang_code],
                max_decoding_length=768,
            )

            for idx, result in zip(batch_indices, results):
                translation = tokenizer.decode(result.hypotheses[0])
                df.at[idx, tgt_col] = translation

            done += len(batch_indices)
            elapsed = time.time() - t_t0
            rate = done / (elapsed / 60) if elapsed > 0 else 0
            eta = (total - done) / rate if rate > 0 else 0
            pct = done / total * 100
            total_elapsed = time.time() - t_start
            task_rate = (done / (elapsed / 60)) if elapsed > 0 else 0
            total_rate = (sum(len(get_todo(df, t)) for t in ["text_twi", "text_ewe", "generated_question_twi", "generated_question_ewe"]) - (total - done)) / (total_elapsed / 60) if total_elapsed > 0 else 0
            print(
                f"    {done}/{total} ({pct:.1f}%)  "
                f"{rate:.0f} rows/min  "
                f"ETA: {eta:.0f} min"
            )

            if done % CHECKPOINT_EVERY == 0 or done >= total:
                df.to_parquet(OUTPUT_DIR / "checkpoint.parquet", index=False)

        print(f"  ✅ {tgt_col} done in {(time.time()-t_t0)/60:.1f} min")

    out_path = OUTPUT_DIR / "translated_full.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\n✅ Final output: {out_path} ({len(df)} rows)")
    print(f"Total time: {(time.time()-t_start)/60:.1f} min")

    # Per-language CSVs
    for lang_suffix, lang_name in [("twi", "Twi"), ("ewe", "Ewe")]:
        cols = [
            c for c in ["source_type", "source", "page_range"]
            if c in df.columns
        ] + ["text", "generated_question",
             f"text_{lang_suffix}", f"generated_question_{lang_suffix}"]
        existing = [c for c in cols if c in df.columns]
        sub = df[existing].copy()
        csv_path = OUTPUT_DIR / f"{lang_name}_{lang_suffix}.csv"
        sub.to_csv(csv_path, index=False)
        print(f"  {csv_path.name}: {len(sub)} rows")


if __name__ == "__main__":
    main()
