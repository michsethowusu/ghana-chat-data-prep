# Ghana Chat Data Prep

End-to-end pipeline for preparing and translating the
[ghananlpcommunity/ghana-chat](https://huggingface.co/datasets/ghananlpcommunity/ghana-chat)
dataset (226,300 conversations) into Twi (ak), Ewe (ee), and Ga (gaa) using an
Amharic pivot via Google Translate.

## Overview

```
ghananlpcommunity/ghana-chat (226,300 conversations)
        │
        ▼
prepare_ghana_chat.py     Extract text + generated_question from conversations
        │
        ▼
    base.parquet
        │
        ▼
clean_text.py             Normalize numbers/dates/units/currency → words
        │                  (also patches existing checkpoints)
        ▼
    base_cleaned.parquet
        │
        ▼
translate_pivot.py         EN → Amharic → {Twi, Ewe, Ga}
        │                  (8 stages, checkpointed, auto-cooldown)
        ▼
    translated_full.parquet
        │
        ▼
push_translated.py         Push 5 datasets to Hugging Face Hub
        │
        ▼
ghananlpcommunity/ghana-chat-corpus          (English, 226,300 rows)
ghananlpcommunity/ghana-chat-corpus-ak       (Twi, 226,300 rows)
ghananlpcommunity/ghana-chat-corpus-ee       (Ewe, 226,300 rows)
ghananlpcommunity/ghana-chat-corpus-gaa      (Ga, 226,300 rows)
ghananlpcommunity/ghana-chat-corpus-multilingual  (all 4, ~906k rows)
```

## Scripts

### 1. `prepare_ghana_chat.py`
Loads the `ghananlpcommunity/ghana-chat` dataset from Hugging Face and extracts:
- `text` — all assistant responses joined by `\n\n`
- `generated_question` — first user message
- `source_type` / `source` — metadata columns

**Input:** `ghananlpcommunity/ghana-chat` (HF dataset)
**Output:** `base.parquet` (226,300 rows)

### 2. `clean_text.py`
Rule-based text normalization that converts numbers, dates, ordinals, currency
(symbols & ISO codes), percentages, and abbreviated units to descriptive word form.
Built on [num2words](https://github.com/savoirfairelinux/num2words) and the
[num2desc](https://github.com/GhanaNLP/num2desc) package logic.

**What it converts:**
| Input | Output |
|-------|--------|
| `$50` | `fifty US dollars` |
| `GHS 2 million` | `two million Ghana cedis` |
| `January 15, 1990` | `the fifteenth of January in the year nineteen ninety` |
| `25%` | `twenty-five percent` |
| `5 km` | `five kilometers` |
| `1.5 kg` | `one point five kilograms` |
| `3rd` | `third` |

**Checkpoint patching:** After cleaning, the script patches existing translation
checkpoints — setting translation columns to `None` for rows that changed, so only
modified rows are re-translated. Unchanged rows keep their existing translations.

**Input:** `base.parquet`
**Output:** `base_cleaned.parquet` + patched checkpoints

### 3. `translate_pivot.py`
Two-stage pivot translation: **EN → Amharic (am) → {Twi (ak), Ewe (ee), Ga (gaa)}**

Uses the [michsethowusu/py-googletrans](https://github.com/michsethowusu/py-googletrans)
fork with async concurrent requests.

**8 stages:**
| Stage | Direction | Column pair |
|-------|-----------|-------------|
| `en2am_text` | EN→AM | `text` → `text_am` |
| `en2am_gq` | EN→AM | `generated_question` → `generated_question_am` |
| `am2ak_text` | AM→Twi | `text_am` → `text_ak` |
| `am2ak_gq` | AM→Twi | `generated_question_am` → `generated_question_ak` |
| `am2ee_text` | AM→Ewe | `text_am` → `text_ee` |
| `am2ee_gq` | AM→Ewe | `generated_question_am` → `generated_question_ee` |
| `am2gaa_text` | AM→Ga | `text_am` → `text_gaa` |
| `am2gaa_gq` | AM→Ga | `generated_question_am` → `generated_question_gaa` |

**Features:**
- Async concurrent requests (50 concurrent batches of 20 texts)
- Auto-checkpoint every 100 waves (resume from where you left off)
- Cooldown every 120 min (5–8 min pause) to avoid Google throttling
- Retry on empty/unchanged results (3×), fallback to source text
- Auto-push to HF Hub after all 8 stages complete

**Input:** `base_cleaned.parquet`
**Output:** `translated_full.parquet`

### 4. `push_translated.py`
Pushes 5 datasets to Hugging Face Hub under `ghananlpcommunity/`:

| Dataset | Rows | Description |
|---------|------|-------------|
| `ghana-chat-corpus` | 226,300 | English base |
| `ghana-chat-corpus-ak` | 226,300 | Twi translations |
| `ghana-chat-corpus-ee` | 226,300 | Ewe translations |
| `ghana-chat-corpus-gaa` | 226,300 | Ga translations |
| `ghana-chat-corpus-multilingual` | ~906k | All 4 languages shuffled |

Merges auto-generated HF README metadata (`configs`, `dataset_info`) with custom
README content to ensure the dataset viewer works correctly.

### 5. `translate_nllb.py` (alternative approach)
NLLB-3.3B translation via CTranslate2 (INT8 quantization) for GPU-based direct
translation. Abandoned in favor of the Google Translate pivot approach due to
better quality for Ghanaian languages. Included for reference.

### 6. `push_to_hf.py` (broader project)
Pushes generated content-writer prompts to HF as
`ghananlpcommunity/ghanaian-corpus-generate`. Part of the broader Ghana research
corpus project, included for context.

## Setup

```bash
pip install -r requirements.txt
export HF_TOKEN=your_token_here
```

## Usage

```bash
# 1. Extract conversations from ghana-chat
python3 prepare_ghana_chat.py

# 2. Normalize text (numbers/dates/units/currency → words)
python3 clean_text.py

# 3. Translate (EN → AM → {ak, ee, gaa})
python3 translate_pivot.py
# or with custom input:
python3 translate_pivot.py --input /path/to/base_cleaned.parquet

# 4. Push to Hugging Face (auto-run after translation, or manually)
python3 push_translated.py
```

## Configuration

Edit the `BASE_DIR` constant at the top of each script to point to your working
directory. Key settings in `translate_pivot.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `BATCH_SIZE` | 20 | Texts per API call |
| `MAX_CONCURRENT` | 50 | Concurrent API calls |
| `CHECKPOINT_EVERY` | 100 | Waves between checkpoints |
| `COOLDOWN_INTERVAL` | 120 | Minutes of work before cooldown |
| `COOLDOWN_MIN/MAX` | 5–8 | Cooldown duration range (min) |
| `MAX_RETRIES` | 3 | Retries for empty/unchanged results |

## Key Design Decisions

1. **Amharic pivot** — Google Translate doesn't support direct EN→Twi/Ewe/Ga well,
   so we translate EN→Amharic first (high quality), then Amharic→target. This
   produces better translations than direct EN→target.

2. **Text cleaning before translation** — Numbers, dates, and abbreviations are
   converted to descriptive words (e.g., `$50` → `fifty US dollars`) before
   translation, so the target language gets the full meaning instead of digits.

3. **Checkpoint patching** — When text is re-cleaned, only modified rows have their
   translations cleared. Unchanged rows keep existing translations, saving ~75% of
   API calls on re-runs.

4. **50 concurrent batches** — Higher concurrency (50 vs 10) gives ~10x speedup
   (4500 vs 450 rows/min). Google throttling causes occasional retries but the
   cooldown logic handles it.

5. **README merge for HF viewer** — `push_to_hub()` auto-generates a README with
   `configs`/`dataset_info` fields. We merge our custom README into it instead of
   overwriting, so the HF dataset viewer can find the parquet files.

## Output Datasets

All datasets are public on Hugging Face:
- [ghana-chat-corpus](https://huggingface.co/datasets/ghananlpcommunity/ghana-chat-corpus)
- [ghana-chat-corpus-ak](https://huggingface.co/datasets/ghananlpcommunity/ghana-chat-corpus-ak)
- [ghana-chat-corpus-ee](https://huggingface.co/datasets/ghananlpcommunity/ghana-chat-corpus-ee)
- [ghana-chat-corpus-gaa](https://huggingface.co/datasets/ghananlpcommunity/ghana-chat-corpus-gaa)
- [ghana-chat-corpus-multilingual](https://huggingface.co/datasets/ghananlpcommunity/ghana-chat-corpus-multilingual)

## Related Repos

- [GhanaNLP/num2desc](https://github.com/GhanaNLP/num2desc) — Standalone text normalizer package
- [michsethowusu/py-googletrans](https://github.com/michsethowusu/py-googletrans) — Google Translate fork used for translation

## License

MIT
