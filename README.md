# Ghana Chat Data Prep

End-to-end pipeline for preparing and translating the
[ghananlpcommunity/ghana-chat](https://huggingface.co/datasets/ghananlpcommunity/ghana-chat)
dataset into Twi (ak), Ewe (ee), and Ga (gaa) using an Amharic pivot via Google Translate.

## Pipeline

```
prepare_ghana_chat.py  →  clean_text.py  →  translate_pivot.py  →  push_translated.py
   (extract)              (normalize)       (translate)            (push to HF)
```

### 1. `prepare_ghana_chat.py`
Loads the `ghananlpcommunity/ghana-chat` dataset from Hugging Face and extracts:
- `text` — all assistant responses joined by `\n\n`
- `generated_question` — first user message
- `source_type` / `source` — metadata

Output: `base.parquet` (226,300 rows)

### 2. `clean_text.py`
Rule-based text normalization that converts numbers, dates, ordinals, currency
(symbols & codes), percentages, and abbreviated units to descriptive word form.
Also patches existing translation checkpoints so only modified rows are re-translated.

Output: `base_cleaned.parquet`

Uses the [num2desc](https://github.com/GhanaNLP/num2desc) normalization logic.

### 3. `translate_pivot.py`
Two-stage pivot translation: **EN → Amharic (am) → {Twi (ak), Ewe (ee), Ga (gaa)}**

Features:
- `py-googletrans` fork ([michsethowusu/py-googletrans](https://github.com/michsethowusu/py-googletrans)) with async concurrent requests
- Fixed batch size (20 texts/batch), 10 concurrent batches
- Auto-checkpoint every 100 waves (resume from where you left off)
- Cooldown every 120 min (5–8 min pause) to avoid Google throttling
- Retry on empty/unchanged results (3×), fallback to source text
- Auto-push to HF Hub after all 8 stages complete

8 stages:
| Stage | Direction | Column pair |
|-------|-----------|-------------|
| en2am_text | EN→AM | text → text_am |
| en2am_gq | EN→AM | generated_question → generated_question_am |
| am2ak_text | AM→Twi | text_am → text_ak |
| am2ak_gq | AM→Twi | generated_question_am → generated_question_ak |
| am2ee_text | AM→Ewe | text_am → text_ee |
| am2ee_gq | AM→Ewe | generated_question_am → generated_question_ee |
| am2gaa_text | AM→Ga | text_am → text_gaa |
| am2gaa_gq | AM→Ga | generated_question_am → generated_question_gaa |

Output: `translated_full.parquet`

### 4. `push_translated.py`
Pushes 5 datasets to Hugging Face Hub under `ghananlpcommunity/`:

| Dataset | Rows | Description |
|---------|------|-------------|
| `ghana-chat-corpus` | 226,300 | English base |
| `ghana-chat-corpus-ak` | ~226k | Twi translations |
| `ghana-chat-corpus-ee` | ~226k | Ewe translations |
| `ghana-chat-corpus-gaa` | ~226k | Ga translations |
| `ghana-chat-corpus-multilingual` | ~906k | All 4 languages shuffled |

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

Edit the `BASE_DIR` constant at the top of each script to point to your working directory.
Key settings in `translate_pivot.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `BATCH_SIZE` | 20 | Texts per API call |
| `MAX_CONCURRENT` | 10 | Concurrent API calls |
| `COOLDOWN_INTERVAL` | 120 | Minutes before cooldown |
| `COOLDOWN_MIN/MAX` | 5–8 | Cooldown duration range |

## Requirements

- Python 3.10+
- Google Translate API access (via `py-googletrans` fork)
- Hugging Face account with write access to `ghananlpcommunity/`

## License

MIT
