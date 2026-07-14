#!/usr/bin/env python3
"""Translate English text + prompts → Thai (pivot) → Twi (ak), Ewe (ee), Ga (gaa).

Two-stage pivot pipeline with dynamic char-based batching + concurrency.
Translates both `text` and `generated_question` columns per language.

Usage:
  python3 translate_pivot.py                                    # default input
  python3 translate_pivot.py --input /path/to/input.parquet     # custom input
"""

import argparse
import asyncio
import json
import random
import time
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from googletrans import Translator

# === CONFIG ===
BASE_DIR = Path("/mnt/volume_d2wey28/projects/ghana-research-corpus")
INPUT_PARQUET = BASE_DIR / "ghana_chat_processed" / "base_cleaned.parquet"
OUTPUT_DIR = BASE_DIR / "ghana_chat_processed" / "translations"

BATCH_SIZE = 20
MAX_CONCURRENT = 10
CHECKPOINT_EVERY = 100
MAX_RETRIES = 3
RETRY_DELAY = 2
COOLDOWN_INTERVAL = 120  # minutes of work before cooldown
COOLDOWN_MIN = 5          # min cooldown minutes
COOLDOWN_MAX = 8          # max cooldown minutes

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STAGES = [
    {"name": "en2am_text", "lang": "am", "pairs": [("text", "text_am")]},
    {"name": "en2am_gq",   "lang": "am", "pairs": [("generated_question", "generated_question_am")]},
    {"name": "am2ak_text", "lang": "ak", "pairs": [("text_am", "text_ak")]},
    {"name": "am2ak_gq",   "lang": "ak", "pairs": [("generated_question_am", "generated_question_ak")]},
    {"name": "am2ee_text", "lang": "ee", "pairs": [("text_am", "text_ee")]},
    {"name": "am2ee_gq",   "lang": "ee", "pairs": [("generated_question_am", "generated_question_ee")]},
    {"name": "am2gaa_text", "lang": "gaa", "pairs": [("text_am", "text_gaa")]},
    {"name": "am2gaa_gq",   "lang": "gaa", "pairs": [("generated_question_am", "generated_question_gaa")]},
]


def load_df(input_path: Path) -> pd.DataFrame:
    df = pd.read_parquet(input_path)
    print(f"Loaded {len(df)} rows from {input_path}")
    all_tgt_cols = set()
    for stage in STAGES:
        for _, tgt in stage["pairs"]:
            all_tgt_cols.add(tgt)
    for col in all_tgt_cols:
        if col not in df.columns:
            df[col] = None
    return df


def checkpoint_path(stage_name: str) -> Path:
    return OUTPUT_DIR / f"checkpoint_{stage_name}.parquet"


def build_batches(todo_indices: List[int], batch_size: int) -> List[List[int]]:
    return [todo_indices[i:i + batch_size] for i in range(0, len(todo_indices), batch_size)]


async def translate_batch(
    translator: Translator, texts: List[str], dest: str
) -> List[str]:
    translations = [None] * len(texts)
    pending = list(range(len(texts)))

    for attempt in range(MAX_RETRIES + 1):
        if not pending:
            break
        pending_texts = [texts[i] for i in pending]
        try:
            results = await translator.translate(pending_texts, dest=dest)
            if isinstance(results, list):
                batch_results = [r.text for r in results]
            else:
                batch_results = [results.text]

            still_empty = []
            for pos, trans in zip(pending, batch_results):
                if trans is None or trans.strip() == "":
                    still_empty.append(pos)
                elif trans.strip() == texts[pos].strip():
                    still_empty.append(pos)
                else:
                    translations[pos] = trans
            pending = still_empty

            if pending and attempt < MAX_RETRIES:
                wait = RETRY_DELAY * (attempt + 1)
                print(f"  {len(pending)} empty/unchanged results, retry {attempt+1}/{MAX_RETRIES} after {wait}s")
                await asyncio.sleep(wait)
        except Exception as e:
            if attempt < MAX_RETRIES:
                wait = RETRY_DELAY * (attempt + 1)
                print(f"  Retry {attempt+1}/{MAX_RETRIES} after {wait}s: {e}")
                await asyncio.sleep(wait)
            else:
                print(f"  Failed permanently: {e}")
                for i in pending:
                    translations[i] = texts[i]

    for i in range(len(translations)):
        if translations[i] is None:
            translations[i] = texts[i]

    return translations


async def run_stage(df: pd.DataFrame, stage_cfg: dict):
    stage_name = stage_cfg["name"]
    dest = stage_cfg["lang"]
    pairs = stage_cfg["pairs"]
    cp = checkpoint_path(stage_name)

    if cp.exists():
        print(f"Resuming {stage_name} from checkpoint")
        ckpt_df = pd.read_parquet(cp)
        for col in ckpt_df.columns:
            if col in df.columns:
                df[col] = ckpt_df[col].astype(df[col].dtype)
            else:
                df[col] = ckpt_df[col]

    tgt_cols = [t for _, t in pairs]
    done_mask = df[tgt_cols[0]].notna() & (df[tgt_cols[0]] != "")
    for c in tgt_cols[1:]:
        done_mask &= df[c].notna() & (df[c] != "")

    todo = [i for i in range(len(df)) if not done_mask.iloc[i]]
    total_rows = len(df)
    start_done = int(done_mask.sum())

    if not todo:
        print(f"Stage {stage_name} already complete ({start_done}/{total_rows}).")
        return

    batches = build_batches(todo, BATCH_SIZE)
    total_batches = len(batches)

    print(f"Stage {stage_name} ({dest}): {len(todo)} rows, {total_batches} batches "
          f"({BATCH_SIZE} texts/batch)  [{start_done}/{total_rows} done]")

    t0 = time.time()
    session_start_done = start_done
    session_rows = 0
    last_cooldown = t0
    sem = asyncio.Semaphore(MAX_CONCURRENT)
    checkpoint_counter = 0

    async with Translator() as translator:
        async def translate_pair(batch_indices: List[int], src_col: str, tgt_col: str):
            async with sem:
                texts = [str(df.at[i, src_col]) for i in batch_indices]
                translations = await translate_batch(translator, texts, dest)
                for idx, trans in zip(batch_indices, translations):
                    df.at[idx, tgt_col] = trans

        for wave_start in range(0, total_batches, MAX_CONCURRENT):
            wave = batches[wave_start:wave_start + MAX_CONCURRENT]

            now = time.time()
            if now - last_cooldown >= COOLDOWN_INTERVAL * 60:
                duration = random.uniform(COOLDOWN_MIN, COOLDOWN_MAX) * 60
                print(f"  ☕ Cooldown {COOLDOWN_INTERVAL}min reached — pausing {duration/60:.0f}min")
                df.to_parquet(cp, index=False)
                await asyncio.sleep(duration)
                last_cooldown = time.time()
                print(f"  ☕ Cooldown done, resuming")
            tasks = []
            for batch_indices in wave:
                for src_col, tgt_col in pairs:
                    tasks.append(translate_pair(batch_indices, src_col, tgt_col))

            await asyncio.gather(*tasks)

            done_so_far = start_done + sum(len(b) for b in batches[:wave_start + len(wave)])
            session_rows = done_so_far - session_start_done
            elapsed = time.time() - t0
            rate = session_rows / (elapsed / 60) if elapsed > 0 else 0
            remaining = total_rows - done_so_far
            eta_min = remaining / rate if rate > 0 else 0

            wave_num = wave_start // MAX_CONCURRENT + 1
            total_waves = (total_batches + MAX_CONCURRENT - 1) // MAX_CONCURRENT
            pct = done_so_far / total_rows * 100
            print(
                f"  Wave {wave_num}/{total_waves}  "
                f"({done_so_far}/{total_rows}, {pct:.1f}%)  "
                f"{rate:.0f} rows/min  ETA: {eta_min:.0f} min"
            )

            checkpoint_counter += 1
            if checkpoint_counter >= CHECKPOINT_EVERY or wave_start + MAX_CONCURRENT >= total_batches:
                df.to_parquet(cp, index=False)
                checkpoint_counter = 0
                progress = {
                    "stage": stage_name,
                    "done_rows": done_so_far,
                    "total_rows": total_rows,
                    "session_rows": session_rows,
                    "elapsed_min": round(elapsed / 60, 1),
                    "rate_rows_per_min": round(rate, 1),
                    "eta_min": round(eta_min, 1),
                }
                (OUTPUT_DIR / f"progress_{stage_name}.json").write_text(
                    json.dumps(progress, indent=2)
                )

    df.to_parquet(cp, index=False)
    print(f"Stage {stage_name} complete!")


async def main():
    parser = argparse.ArgumentParser(description="Translate corpus with Thai pivot")
    parser.add_argument("--input", type=str, default=str(INPUT_PARQUET),
                        help="Input parquet file path")
    args = parser.parse_args()
    input_path = Path(args.input)

    print("=" * 60)
    print("EN → AM → {ak, ee, gaa}  Translation Pipeline")
    print(f"Input  : {input_path}")
    print(f"Output : {OUTPUT_DIR}")
    print(f"Config : BATCH_SIZE={BATCH_SIZE}, CONCURRENT={MAX_CONCURRENT}, "
          f"COOLDOWN={COOLDOWN_INTERVAL}min every {COOLDOWN_MIN}-{COOLDOWN_MAX}min")
    print(f"Stages : {[s['name'] for s in STAGES]}")
    print("=" * 60)

    df = load_df(input_path)
    t_start = time.time()

    for stage_cfg in STAGES:
        t_s = time.time()
        await run_stage(df, stage_cfg)
        print(f"  {stage_cfg['name']} took {(time.time()-t_s)/60:.1f} min\n")

    out_path = OUTPUT_DIR / "translated_full.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nFull output: {out_path} ({len(df)} rows)")

    # Per-language CSVs with English + translation columns
    meta_cols = [c for c in ["source_type", "source", "page_range"] if c in df.columns]
    lang_map = {"ak": "Twi", "ee": "Ewe", "gaa": "Ga"}
    for lang_code, lang_name in lang_map.items():
        pairs = [("text", f"text_{lang_code}"), ("generated_question", f"generated_question_{lang_code}")]
        cols = meta_cols + ["text", "generated_question"] + [t for _, t in pairs]
        existing = [c for c in cols if c in df.columns]
        sub = df[existing].copy()
        csv_path = OUTPUT_DIR / f"{lang_name}_{lang_code}.csv"
        sub.to_csv(csv_path, index=False)
        print(f"  {csv_path.name}: {len(sub)} rows, columns={existing}")

    print(f"\nTotal time: {(time.time()-t_start)/60:.1f} min")

    # Auto-push to Hugging Face Hub
    print("\n" + "=" * 60)
    print("Pushing to Hugging Face Hub...")
    print("=" * 60)
    try:
        from push_translated import push_all
        push_all(df, meta_cols)
    except Exception as e:
        print(f"Push failed: {e}")
        print("Run push_translated.py manually after fixing.")


if __name__ == "__main__":
    asyncio.run(main())
