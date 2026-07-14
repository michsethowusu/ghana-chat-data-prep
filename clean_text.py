#!/usr/bin/env python3
"""Convert numbers, dates, and abbreviated units to descriptive word form (rule-based).

Usage: python3 clean_text.py
"""

import re
import time
from pathlib import Path

import pandas as pd
from num2words import num2words

BASE_DIR = Path("/mnt/volume_d2wey28/projects/ghana-research-corpus")
INPUT_PARQUET = BASE_DIR / "ghana_chat_processed" / "base.parquet"
OUTPUT_PARQUET = BASE_DIR / "ghana_chat_processed" / "base_cleaned.parquet"
TRANSLATIONS_DIR = BASE_DIR / "ghana_chat_processed" / "translations"

MONTHS_PAT = r"(January|February|March|April|May|June|July|August|September|October|November|December)"

UNIT_MAP = {
    # Length
    "km": "kilometers", "m": "meters", "cm": "centimeters", "mm": "millimeters",
    "mi": "miles", "yd": "yards", "ft": "feet", "in": "inches",
    # Mass
    "kg": "kilograms", "g": "grams", "mg": "milligrams", "tonne": "tonnes", "tonnes": "tonnes",
    "ton": "tons", "tons": "tons", "lb": "pounds", "oz": "ounces",
    # Volume
    "l": "liters", "ml": "milliliters", "gal": "gallons", "pt": "pints", "qt": "quarts",
    # Speed
    "kph": "kilometers per hour", "km/h": "kilometers per hour", "mph": "miles per hour",
    "m/s": "meters per second",
    # Power
    "w": "watts", "W": "watts", "kW": "kilowatts", "MW": "megawatts", "GW": "gigawatts",
    "hp": "horsepower",
    # Energy
    "kWh": "kilowatt-hours", "MWh": "megawatt-hours", "GWh": "gigawatt-hours",
    "j": "joules", "J": "joules", "kJ": "kilojoules", "MJ": "megajoules",
    # Frequency
    "Hz": "hertz", "kHz": "kilohertz", "MHz": "megahertz", "GHz": "gigahertz",
    # Temperature
    "°C": "degrees Celsius", "°F": "degrees Fahrenheit", "K": "kelvin",
    # Pressure
    "kPa": "kilopascals", "psi": "pounds per square inch", "bar": "bar", "atm": "atmospheres",
    # Area
    "ha": "hectares", "hectare": "hectares", "acre": "acres", "acres": "acres",
    # Data
    "b": "bits", "B": "bytes", "KB": "kilobytes", "MB": "megabytes",
    "GB": "gigabytes", "TB": "terabytes",
    # Time
    "hr": "hours", "min": "minutes", "sec": "seconds", "ms": "milliseconds",
    # Electrical
    "V": "volts", "A": "amps", "mA": "milliamps", "Ω": "ohms",
}
CURR_SYM = {"$": "US dollars", "€": "euros", "£": "pounds sterling", "₵": "Ghana cedis"}
CURR_CODE = {
    # Africa
    "GHS": "Ghana cedis", "NGN": "Nigerian naira", "KES": "Kenyan shillings",
    "UGX": "Ugandan shillings", "TZS": "Tanzanian shillings", "ZAR": "South African rand",
    "XOF": "West African francs", "XAF": "Central African francs",
    "RWF": "Rwandan francs", "ZMW": "Zambian kwacha", "MWK": "Malawian kwacha",
    "MZN": "Mozambican metical", "BWP": "Botswana pula", "MUR": "Mauritian rupees",
    "ETB": "Ethiopian birr", "EGP": "Egyptian pounds", "DZD": "Algerian dinars",
    "MAD": "Moroccan dirhams", "GMD": "Gambian dalasi", "SLL": "Sierra Leonean leones",
    "LRD": "Liberian dollars", "GNF": "Guinean francs", "CDF": "Congolese francs",
    "AOA": "Angolan kwanza", "ZWL": "Zimbabwean dollars",
    # Global
    "USD": "US dollars", "EUR": "euros", "GBP": "pounds sterling",
    "JPY": "Japanese yen", "CNY": "Chinese yuan", "INR": "Indian rupees",
    "CAD": "Canadian dollars", "AUD": "Australian dollars", "CHF": "Swiss francs",
    "SEK": "Swedish kronor", "NOK": "Norwegian kroner", "DKK": "Danish kroner",
    "NZD": "New Zealand dollars", "KRW": "South Korean won", "SGD": "Singapore dollars",
    "MYR": "Malaysian ringgit", "THB": "Thai baht", "PHP": "Philippine pesos",
    "IDR": "Indonesian rupiah", "VND": "Vietnamese dong", "BRL": "Brazilian reals",
    "MXN": "Mexican pesos", "ARS": "Argentine pesos", "CLP": "Chilean pesos",
    "COP": "Colombian pesos", "PEN": "Peruvian soles", "RUB": "Russian rubles",
    "TRY": "Turkish lira", "SAR": "Saudi riyals", "AED": "UAE dirhams",
    "ILS": "Israeli shekels", "HKD": "Hong Kong dollars", "TWD": "Taiwan dollars",
    "PKR": "Pakistani rupees", "BDT": "Bangladeshi taka", "LKR": "Sri Lankan rupees",
    "NPR": "Nepalese rupees",
}

_RE_DIGIT = re.compile(r"\d")

def has_nums(t):
    return bool(_RE_DIGIT.search(t)) if isinstance(t, str) else False

def _n(n):
    try: return num2words(n)
    except: return str(n)

def _ord(n):
    try: return num2words(n, ordinal=True)
    except: return str(n)

def _year(y):
    if 2000 <= y <= 2099:
        r = y % 100
        return "twenty " + _n(r) if r else "twenty"
    if 1000 <= y <= 1999:
        h = y // 100
        r = y % 100
        return (_n(h) + " hundred") if r == 0 else (_n(h) + " " + _n(r))
    return _n(y)

def _replace_date1(m):
    try: return f"the {_ord(int(m.group(3)))} of {m.group(1)} in the year {_year(int(m.group(4)))}"
    except: return m.group(0)

def _replace_date2(m):
    try: return f"the {_ord(int(m.group(1)))} of {m.group(2)} in the year {_year(int(m.group(4)))}"
    except: return m.group(0)

def _replace_date3(m):
    try: return f"the {_ord(int(m.group(1)))} of {m.group(2)}"
    except: return m.group(0)

def _replace_ord(m):
    try: return _ord(int(m.group(1)))
    except: return m.group(0)

def _replace_currency(m):
    try:
        if m.group(1):
            sym = m.group(1)
            amt_str = m.group(2)
            scale = (m.group(3) or "").lower()
            curr_name = CURR_SYM.get(sym, sym)
        else:
            code = m.group(4)
            amt_str = m.group(5)
            scale = (m.group(6) or "").lower()
            curr_name = CURR_CODE.get(code.upper(), code)
        amt = float(amt_str.replace(",", ""))
        whole = int(amt)
        frac = round(amt - whole, 2)
        if frac == 0:
            return f"{_n(whole)} {scale} {curr_name}".strip()
        frac_s = f"{frac:.2f}".split(".")[1]
        fwords = " ".join(_n(int(d)) for d in frac_s)
        return f"{_n(whole)} point {fwords} {scale} {curr_name}".strip()
    except:
        return m.group(0)

def _replace_pct(m):
    try:
        v = float(m.group(1))
        w = int(v)
        f = v - w
        if f == 0:
            return _n(w) + " percent"
        dec = " ".join(_n(int(d)) for d in str(v).split(".")[1])
        return _n(w) + " point " + dec
    except:
        return m.group(0)

def _replace_unit(m):
    try:
        n_str = m.group(1).replace(",", "")
        unit = m.group(2).lower()
        name = UNIT_MAP.get(unit, m.group(2))
        if "." in n_str:
            whole, frac = n_str.split(".")
            w = _n(int(whole)) if int(whole) else ""
            f = " ".join(_n(int(d)) for d in frac)
            return f"{w} point {f} {name}".strip()
        return _n(int(n_str)) + " " + name
    except:
        return m.group(0)

def _replace_num(m):
    s = m.group(0)
    try:
        if "." in s:
            p = s.split(".")
            return _n(int(p[0])) + " point " + " ".join(_n(int(d)) for d in p[1])
        return _n(int(s))
    except:
        return s

_RE_DATE1 = re.compile(rf"({MONTHS_PAT})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})", re.I)
_RE_DATE2 = re.compile(rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTHS_PAT}),?\s+(\d{{4}})", re.I)
_RE_DATE3 = re.compile(rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+({MONTHS_PAT})\b", re.I)
_RE_ORD = re.compile(r"\b(\d+)(st|nd|rd|th)\b", re.I)
_RE_CURR = re.compile(
    r"(?:([\$€£₵])\s*([\d,.]+)\s*(million|billion|trillion)?"
    r"|(" + "|".join(sorted(CURR_CODE.keys(), key=lambda k: -len(k))) + r")\s*([\d,.]+)\s*(million|billion|trillion)?)",
    re.I,
)
_RE_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_unit_keys = sorted(UNIT_MAP.keys(), key=lambda k: (-len(k), k))
_RE_UNIT = re.compile(r"(\d[\d,]*\.?\d*)\s*(" + "|".join(re.escape(k) for k in _unit_keys) + r")", re.I)
_RE_NUM = re.compile(r"\b\d+(?:\.\d+)?\b")


def clean_text(text: str) -> str:
    if not isinstance(text, str) or not _RE_DIGIT.search(text):
        return text

    t = _RE_DATE1.sub(_replace_date1, text)
    t = _RE_DATE2.sub(_replace_date2, t)
    t = _RE_DATE3.sub(_replace_date3, t)
    t = _RE_ORD.sub(_replace_ord, t)
    t = _RE_CURR.sub(_replace_currency, t)
    t = _RE_PCT.sub(_replace_pct, t)
    t = _RE_UNIT.sub(_replace_unit, t)
    t = _RE_NUM.sub(_replace_num, t)
    return t


def main():
    print("=" * 60)
    print("Text Cleaning (rule-based)")
    print("=" * 60)

    df = pd.read_parquet(INPUT_PARQUET)
    total = len(df)
    print(f"Loaded {total} rows")

    orig_text = df["text"].astype(str)
    orig_gq = df["generated_question"].astype(str)

    text_mask = orig_text.apply(has_nums)
    gq_mask = orig_gq.apply(has_nums)
    print(f"Text rows with numbers: {text_mask.sum()}")
    print(f"GQ rows with numbers: {gq_mask.sum()}")

    t0 = time.time()
    df.loc[text_mask, "text"] = orig_text[text_mask].apply(clean_text)
    t1 = time.time()
    print(f"  Text cleaning: {(t1 - t0) / 60:.1f} min")

    df.loc[gq_mask, "generated_question"] = orig_gq[gq_mask].apply(clean_text)
    t2 = time.time()
    print(f"  GQ cleaning: {(t2 - t1) / 60:.1f} min")
    print(f"  Total: {(t2 - t0) / 60:.1f} min")

    changed_text = df["text"] != orig_text
    changed_gq = df["generated_question"] != orig_gq
    changed_any = changed_text | changed_gq
    print(f"\nModified text: {changed_text.sum()}")
    print(f"Modified GQ: {changed_gq.sum()}")
    print(f"Any change: {changed_any.sum()}")

    df.to_parquet(OUTPUT_PARQUET, index=False)
    print(f"\nSaved: {OUTPUT_PARQUET}")

    ckpt_files = sorted(TRANSLATIONS_DIR.glob("checkpoint_*.parquet"))
    if ckpt_files:
        print(f"\nPatching {len(ckpt_files)} checkpoints...")
        for ckpt_file in ckpt_files:
            ckpt = pd.read_parquet(ckpt_file)
            ckpt["text"] = df["text"].values
            ckpt["generated_question"] = df["generated_question"].values
            for col in ckpt.columns:
                if col.startswith("text_") and col.endswith(("_am", "_ak", "_ee", "_gaa")):
                    ckpt.loc[changed_text.values, col] = None
                elif col.startswith("generated_question_") and col.endswith(("_am", "_ak", "_ee", "_gaa")):
                    ckpt.loc[changed_gq.values, col] = None
            ckpt.to_parquet(ckpt_file, index=False)
        print("  Done patching checkpoints")
    else:
        print("  No checkpoints to patch")

    print("\nDone! Ready to restart translation pipeline.")


if __name__ == "__main__":
    main()
