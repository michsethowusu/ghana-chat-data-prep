#!/usr/bin/env python3
"""Push translated datasets to Hugging Face Hub.

Creates:
  - ghananlpcommunity/ghana-chat-corpus       (English base)
  - ghananlpcommunity/ghana-chat-corpus-ak    (Twi)
  - ghananlpcommunity/ghana-chat-corpus-ee    (Ewe)
  - ghananlpcommunity/ghana-chat-corpus-gaa   (Ga)
  - ghananlpcommunity/ghana-chat-corpus-multilingual  (all 4 shuffled)

Usage:
  python3 push_translated.py         # reads from default path
  HF_TOKEN=hf_xxx python3 push_translated.py
"""

import os
import re
import sys
from pathlib import Path

import pandas as pd
from datasets import Dataset
from huggingface_hub import HfApi, hf_hub_download

BASE_DIR = Path("/mnt/volume_d2wey28/projects/ghana-research-corpus")
INPUT_PATH = BASE_DIR / "ghana_chat_processed" / "translations" / "translated_full.parquet"
LANG_CODES = {"ak": "Twi", "ee": "Ewe", "gaa": "Ga"}
EN_COLS = ["text", "generated_question"]
HF_TOKEN = os.environ.get("HF_TOKEN")
api = HfApi()


def merge_readme(repo_id: str, custom_readme: str) -> str:
    """Download the auto-generated README (with configs/dataset_info),
    extract its YAML metadata, and merge with our custom content."""
    try:
        path = hf_hub_download(repo_id, "README.md", repo_type="dataset", token=HF_TOKEN, force_download=True)
        auto = Path(path).read_text()
        m = re.match(r"^---\n(.*?)\n---\n?(.*)", auto, re.DOTALL)
        if m:
            auto_meta = m.group(1)
            cm = re.match(r"^---\n(.*?)\n---\n?(.*)", custom_readme, re.DOTALL)
            if cm:
                custom_meta = cm.group(1)
                custom_body = cm.group(2)
                # Get top-level keys from auto metadata
                auto_keys = set()
                for line in auto_meta.split("\n"):
                    if line and not line[0].isspace() and not line.startswith("-"):
                        k = line.split(":")[0].strip()
                        if k:
                            auto_keys.add(k)
                # Merge: auto fields first, then custom fields not in auto
                # Need to capture multi-line values (indented lines after a key)
                merged_lines = list(auto_meta.split("\n"))
                custom_lines = custom_meta.split("\n")
                i = 0
                while i < len(custom_lines):
                    line = custom_lines[i]
                    if line and not line[0].isspace() and not line.startswith("-"):
                        k = line.split(":")[0].strip()
                        if k and k not in auto_keys:
                            # Add this key and all its indented sub-lines
                            merged_lines.append(line)
                            i += 1
                            while i < len(custom_lines) and (custom_lines[i].startswith(" ") or custom_lines[i].startswith("-")):
                                merged_lines.append(custom_lines[i])
                                i += 1
                            continue
                    i += 1
                merged = "\n".join(merged_lines)
                return f"---\n{merged}\n---\n{custom_body}"
        return custom_readme
    except Exception as e:
        print(f"  Warning: could not merge README ({e})")
        return custom_readme


def upload_readme(repo_id: str, custom_readme: str):
    """Upload README with preserved auto-generated metadata."""
    merged = merge_readme(repo_id, custom_readme)
    api.upload_file(
        path_or_fileobj=merged.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        token=HF_TOKEN,
        repo_type="dataset",
    )


def check_input():
    if not INPUT_PATH.exists():
        print(f"Input not found: {INPUT_PATH}")
        print("Has translation finished?")
        sys.exit(1)
    if not HF_TOKEN:
        print("HF_TOKEN environment variable not set!")
        sys.exit(1)
    print(f"Input: {INPUT_PATH}")
    df = pd.read_parquet(INPUT_PATH)
    print(f"Rows: {len(df)}, Columns: {list(df.columns)}")
    return df


def readme_per_lang(lang_code: str, lang_name: str) -> str:
    return f"""---
language:
- en
- {lang_code}
license: mit
tags:
- ghana
- translation
- nlp
- african-languages
datasets:
- ghananlpcommunity/ghana-chat
---

# Ghanaian Corpus — {lang_name} ({lang_code})

English–{lang_name} parallel corpus derived from
[ghananlpcommunity/ghana-chat](https://huggingface.co/datasets/ghananlpcommunity/ghana-chat).

Each row contains an English conversation snippet and its generated question, alongside
their {lang_name} translations via Google Translate (Amharic pivot).

## Schema

| Column | Description |
|--------|-------------|
| `source_type` | Source category (e.g., news, parliament) |
| `source` | Original source name |
| `text` | English conversation (all assistant responses joined) |
| `generated_question` | First user message in the conversation |
| `text_{lang_code}` | {lang_name} translation of `text` |
| `generated_question_{lang_code}` | {lang_name} translation of `generated_question` |

## Build

1. Extract conversations from `ghananlpcommunity/ghana-chat`
2. Translate (EN → AM → {lang_code}): `py-googletrans` fork, Amharic pivot

## Intended Use

Fine-tuning LLMs for Ghanaian language understanding and generation tasks.

## Citation

```
@software{{ghana-nlp-translation,
  title = {{Ghanaian Corpus — {lang_name} Translation}},
  author = {{Owusu, Mich-Seth and Ghana NLP Community}},
  year = {{2026}},
}}
```
"""


def readme_english() -> str:
    return f"""---
language:
- en
license: mit
tags:
- ghana
- chat
- nlp
datasets:
- ghananlpcommunity/ghana-chat
---

# Ghana Chat Corpus — English

English-only base dataset extracted from
[ghananlpcommunity/ghana-chat](https://huggingface.co/datasets/ghananlpcommunity/ghana-chat).

Each conversation is split into the first user message (`generated_question`) and all
assistant responses joined by `\\n\\n` (`text`).

## Schema

| Column | Description |
|--------|-------------|
| `source_type` | Source category (e.g., news, parliament) |
| `source` | Original source name |
| `text` | English conversation (all assistant responses joined) |
| `generated_question` | First user message in the conversation |

## Intended Use

Base English corpus for translation pipelines and multilingual LLM training.

## Citation

```
@software{{ghana-chat-corpus,
  title = {{Ghana Chat Corpus — English}},
  author = {{Owusu, Mich-Seth and Ghana NLP Community}},
  year = {{2026}},
}}
```
"""


def readme_multilingual() -> str:
    return f"""---
language:
- en
- ak
- ee
- gaa
license: mit
tags:
- ghana
- multilingual
- translation
- nlp
- african-languages
datasets:
- ghananlpcommunity/ghana-chat
---

# Ghanaian Corpus — Multilingual

Combined dataset of English, Twi (ak), Ewe (ee), and Ga (gaa) conversation
snippets with generated questions. All languages are shuffled together.

## Schema

| Column | Description |
|--------|-------------|
| `text` | Text chunk in the specified language |
| `generated_question` | Generated question in the specified language |
| `lang` | Language code: `en`, `ak`, `ee`, or `gaa` |

## Languages

- **en**: English (original)
- **ak**: Twi (Akan)
- **ee**: Ewe
- **gaa**: Ga

## Build

1. Extract conversations from `ghananlpcommunity/ghana-chat`
2. Translate (EN → AM → target): `py-googletrans` fork, Amharic pivot

## Intended Use

Multilingual LLM training, cross-lingual transfer learning, and Ghanaian language NLP.

## Citation

```
@software{{ghana-nlp-multilingual,
  title = {{Ghanaian Corpus — Multilingual}},
  author = {{Owusu, Mich-Seth and Ghana NLP Community}},
  year = {{2026}},
}}
```
"""


def push_per_language(df: pd.DataFrame, lang_code: str, lang_name: str, meta_cols: list):
    repo_id = f"ghananlpcommunity/ghana-chat-corpus-{lang_code}"
    print(f"\n--- Pushing {lang_name} ({lang_code}) → {repo_id} ---")

    cols = meta_cols + EN_COLS + [f"text_{lang_code}", f"generated_question_{lang_code}"]
    existing = [c for c in cols if c in df.columns]
    sub = df[existing].copy()

    print(f"  Rows: {len(sub)}, Columns: {existing}")
    print(f"  Null text_{lang_code}: {sub[f'text_{lang_code}'].isna().sum()}")

    sub = sub.dropna(subset=[f"text_{lang_code}"]).reset_index(drop=True)
    print(f"  After dropna: {len(sub)}")

    dataset = Dataset.from_pandas(sub)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True, token=HF_TOKEN)
    dataset.push_to_hub(repo_id, token=HF_TOKEN)

    readme = readme_per_lang(lang_code, lang_name)
    upload_readme(repo_id, readme)
    print(f"  Done: {repo_id}")


def push_multilingual(df: pd.DataFrame):
    repo_id = "ghananlpcommunity/ghana-chat-corpus-multilingual"
    print(f"\n--- Pushing Multilingual → {repo_id} ---")

    lang_dfs = []
    for lang_code, lang_name in LANG_CODES.items():
        tgt_cols = [f"text_{lang_code}", f"generated_question_{lang_code}"]
        if all(c in df.columns for c in tgt_cols):
            sub = df[df[tgt_cols[0]].notna() & (df[tgt_cols[1]].notna())]
            lang_sub = pd.DataFrame({
                "text": sub[tgt_cols[0]],
                "generated_question": sub[tgt_cols[1]],
                "lang": lang_code,
            })
            lang_dfs.append(lang_sub)
            print(f"  {lang_name} ({lang_code}): {len(lang_sub)} rows")

    en_sub = pd.DataFrame({
        "text": df["text"],
        "generated_question": df["generated_question"],
        "lang": "en",
    })
    lang_dfs.append(en_sub)
    print(f"  English (en): {len(en_sub)} rows")

    combined = pd.concat(lang_dfs, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"  Combined: {len(combined)} rows, shuffled")

    dataset = Dataset.from_pandas(combined)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True, token=HF_TOKEN)
    dataset.push_to_hub(repo_id, token=HF_TOKEN)

    readme = readme_multilingual()
    upload_readme(repo_id, readme)
    print(f"  Done: {repo_id}")


def push_english_base(df: pd.DataFrame, meta_cols: list):
    repo_id = "ghananlpcommunity/ghana-chat-corpus"
    print(f"\n--- Pushing English base → {repo_id} ---")

    cols = meta_cols + EN_COLS
    existing = [c for c in cols if c in df.columns]
    sub = df[existing].copy()

    print(f"  Rows: {len(sub)}, Columns: {existing}")

    dataset = Dataset.from_pandas(sub)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True, token=HF_TOKEN)
    dataset.push_to_hub(repo_id, token=HF_TOKEN)

    readme = readme_english()
    upload_readme(repo_id, readme)
    print(f"  Done: {repo_id}")


def push_all(df: pd.DataFrame, meta_cols: list):
    """Called from translate_pivot.py after translation finishes."""
    push_english_base(df, meta_cols)
    for lang_code, lang_name in LANG_CODES.items():
        push_per_language(df, lang_code, lang_name, meta_cols)
    push_multilingual(df)
    print("\nAll datasets pushed!")


def main():
    print("=" * 60)
    print("Push Translated Datasets to Hugging Face Hub")
    print("=" * 60)

    df = check_input()
    meta_cols = [c for c in ["source_type", "source"] if c in df.columns]
    push_all(df, meta_cols)
    print("\nDone!")


if __name__ == "__main__":
    main()
