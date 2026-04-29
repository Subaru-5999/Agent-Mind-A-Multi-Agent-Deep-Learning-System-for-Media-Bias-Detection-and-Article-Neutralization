"""
MBIB Dataset Preprocessing — Full Implementation
================================================
Downloads from HuggingFace: mediabiasgroup/mbib-base

8 bias types:
  cognitive-bias | fake-news     | gender-bias   | hate-speech
  linguistic-bias| political-bias| racial-bias   | text-level-bias

Label: 0 = unbiased, 1 = biased

Outputs:
  data/processed/mbib/train.parquet
  data/processed/mbib/dev.parquet
  data/processed/mbib/test.parquet
  data/processed/mbib/stats.json

Usage:
  python data_pipeline/preprocess_mbib.py
  python data_pipeline/preprocess_mbib.py --bias-types political-bias fake-news
  python data_pipeline/preprocess_mbib.py --debug
"""

import sys
import os
import json
import random
import argparse
from pathlib import Path
from collections import defaultdict

# ── Fix: remove project root from sys.path BEFORE any other import ────────────
#
# Problem: sys.path.insert(0, project_root) makes mapbd/ the first search
# location.  The project has a mapbd/datasets/ package, so Python finds that
# instead of the HuggingFace 'datasets' library in site-packages.
#
# Fix: strip the project root (and the CWD entry '' when it resolves to the
# same directory) from sys.path right now, before anything else is imported.
# We add the root back AFTER importing 'datasets' so the rest of the project
# (config, pipeline, etc.) can still import normally.
#
_PROJECT_ROOT = Path(__file__).parent.parent.resolve()

def _without_project_root(path_list):
    """Return path_list with the project root entry removed."""
    clean = []
    for p in path_list:
        try:
            resolved = Path(p if p != "" else os.getcwd()).resolve()
        except (OSError, ValueError):
            clean.append(p)
            continue
        if resolved != _PROJECT_ROOT:
            clean.append(p)
    return clean

_original_sys_path = sys.path[:]
sys.path[:] = _without_project_root(sys.path)

# Import HuggingFace datasets NOW, while project root is absent from sys.path.
# This is the only import of 'datasets' in the entire file — PyArrow extension
# types are registered exactly once, avoiding the ArrowKeyError.
try:
    from datasets import load_dataset as _hf_load_dataset  # noqa: E402
    _HF_DATASETS_OK = True
except ImportError:
    _HF_DATASETS_OK = False

# Restore project root so config, pipeline, and utils import normally.
sys.path[:] = _original_sys_path

import numpy as np
import pandas as pd

sys.path.insert(0, str(_PROJECT_ROOT))
import config

# ─────────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────────

def _extract_text(record):
    for key in ("text", "sentence", "article", "content", "tweet", "comment", "title"):
        val = record.get(key)
        if val and isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_label(record):
    for key in ("label", "labels", "class", "bias_label"):
        val = record.get(key)
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            val = val[0] if val else None
        if val is None:
            continue
        if isinstance(val, float):
            return int(val)
        if isinstance(val, int):
            return val
        if isinstance(val, str):
            return 1 if val.lower() in ("biased", "1", "true", "yes", "bias") else 0
    return None


def _normalize(record, bias_type):
    text  = _extract_text(record)
    label = _extract_label(record)
    if not text or label is None:
        return None
    return {
        "text":       text,
        "label":      label,
        "bias_type":  bias_type,
        "word_count": len(text.split()),
    }


# ─────────────────────────────────────────────────────────────────
# download
# ─────────────────────────────────────────────────────────────────

def download_all(bias_types):
    # _hf_load_dataset is imported at module level (top of file) after
    # temporarily removing the project root from sys.path to avoid the
    # mapbd/datasets/ shadow.  It is always the real HuggingFace function.
    if not _HF_DATASETS_OK:
        print("\n  Could not import HuggingFace 'datasets'.")
        print("  Run:  pip install \"datasets>=2.14.0\" huggingface_hub\n")
        return {}
    load_dataset = _hf_load_dataset

    # Correct usage from official GitHub:
    # load_dataset("mediabiasgroup/mbib-base") returns a single DatasetDict
    # where each key is a bias type (underscore-separated, not hyphen).
    # Keys: cognitive_bias, fake_news, gender_bias, hate_speech,
    #       linguistic_bias, political_bias, racial_bias, text_level_bias

    # Map hyphen config names → actual underscore dataset keys
    key_map = {bt: bt.replace("-", "_") for bt in bias_types}

    repo = config.MBIB_CONFIG["hf_repo"]
    print(f"\n  Repo : {repo}")
    print(f"  Cache: {config.MBIB_CACHE_DIR}\n")
    print(f"  Loading full dataset (all bias types in one call)...", flush=True)

    try:
        full_ds = load_dataset(
            repo,
            cache_dir=str(config.MBIB_CACHE_DIR),
        )
    except Exception as exc:
        print(f"\n  ✗  Failed to load dataset: {exc}")
        return {}

    print(f"  ✓  Available keys: {list(full_ds.keys())}\n")

    results = {}
    for bt, ds_key in key_map.items():
        if ds_key in full_ds:
            # Wrap the single split in a dict so process_one_type works unchanged
            results[bt] = {"train": full_ds[ds_key]}
            print(f"  ✓  {bt:<22}  {len(full_ds[ds_key]):>7,} rows")
        else:
            print(f"  ✗  {bt:<22}  key '{ds_key}' not found in dataset")

    return results


# ─────────────────────────────────────────────────────────────────
# processing
# ─────────────────────────────────────────────────────────────────

def process_one_type(ds_dict, bias_type, cfg):
    min_w = cfg["min_words"]
    max_w = cfg["max_words"]

    hf_to_local = {
        "train":      "train",
        "validation": "dev",
        "dev":        "dev",
        "test":       "test",
    }

    buckets = defaultdict(list)
    skipped = 0

    for hf_split, local_split in hf_to_local.items():
        if hf_split not in ds_dict:
            continue
        for raw in ds_dict[hf_split]:
            norm = _normalize(dict(raw), bias_type)
            if norm is None:
                skipped += 1
                continue
            wc = norm["word_count"]
            if wc < min_w:
                skipped += 1
                continue
            if wc > max_w:
                norm["text"] = " ".join(norm["text"].split()[:max_w])
                norm["word_count"] = max_w
            buckets[local_split].append(norm)

    # If HF only exposes a single train split, carve dev/test ourselves
    if buckets and not buckets.get("dev") and not buckets.get("test"):
        combined = list(buckets["train"])
        random.shuffle(combined)
        n  = len(combined)
        t1 = int(n * cfg["train_ratio"])
        t2 = int(n * (cfg["train_ratio"] + cfg["dev_ratio"]))
        buckets = {
            "train": combined[:t1],
            "dev":   combined[t1:t2],
            "test":  combined[t2:],
        }

    total = sum(len(v) for v in buckets.values())
    print(f"    {bias_type:<22}  "
          f"train={len(buckets.get('train',[])): >5,}  "
          f"dev={len(buckets.get('dev',[])): >5,}  "
          f"test={len(buckets.get('test',[])): >5,}  "
          f"skipped={skipped:,}")
    return dict(buckets)


# ─────────────────────────────────────────────────────────────────
# statistics
# ─────────────────────────────────────────────────────────────────

def build_stats(frames):
    stats = {}
    for split, df in frames.items():
        per_type = {}
        for bt, grp in df.groupby("bias_type"):
            per_type[bt] = {
                "total":    len(grp),
                "biased":   int(grp["label"].sum()),
                "bias_rate":round(float(grp["label"].mean()), 4),
            }
        stats[split] = {
            "total":          len(df),
            "biased":         int(df["label"].sum()),
            "unbiased":       int((df["label"] == 0).sum()),
            "bias_rate":      round(float(df["label"].mean()), 4),
            "word_count_mean":round(float(df["word_count"].mean()), 1),
            "word_count_std": round(float(df["word_count"].std()), 1),
            "word_count_min": int(df["word_count"].min()),
            "word_count_max": int(df["word_count"].max()),
            "bias_types":     df["bias_type"].value_counts().to_dict(),
            "label_per_type": per_type,
        }
    return stats


def print_stats(stats):
    print("\n" + "="*80)
    print("DATASET STATISTICS")
    print("="*80)
    for split, s in stats.items():
        print(f"\n  {split.upper()}  ──  {s['total']:,} samples")
        print(f"    Biased   : {s['biased']:,}  ({s['bias_rate']:.1%})")
        print(f"    Unbiased : {s['unbiased']:,}")
        print(f"    Words    : {s['word_count_mean']:.0f} avg  "
              f"[{s['word_count_min']}–{s['word_count_max']}]")
        print("    Per bias type:")
        for bt, info in sorted(s["label_per_type"].items()):
            print(f"      {bt:<22}  {info['total']:>5,} samples  "
                  f"biased={info['bias_rate']:.0%}")


# ─────────────────────────────────────────────────────────────────
# main pipeline
# ─────────────────────────────────────────────────────────────────

def preprocess_mbib(bias_types=None, debug=False):
    print("="*80)
    print("MBIB PREPROCESSING  (mediabiasgroup/mbib-base)")
    print("="*80)

    if not _HF_DATASETS_OK:
        print()
        print("  ERROR: HuggingFace 'datasets' library not installed in this venv.")
        print("  Run:  pip install \"datasets>=2.14.0\" huggingface_hub")
        print()
        sys.exit(1)

    cfg = config.MBIB_CONFIG
    if bias_types is None:
        bias_types = cfg["bias_types"]

    random.seed(cfg["random_seed"])
    np.random.seed(cfg["random_seed"])

    # 1. Download
    all_ds = download_all(bias_types)
    if not all_ds:
        print("\n❌  Nothing downloaded.")
        return None

    # 2. Process
    print("\n📊  Processing splits ...")
    merged = {"train": [], "dev": [], "test": []}

    for bt, ds_dict in all_ds.items():
        buckets = process_one_type(ds_dict, bt, cfg)
        for split, rows in buckets.items():
            merged[split].extend(rows)

    # 3. DataFrames
    frames = {}
    for split, rows in merged.items():
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df = df.sample(frac=1, random_state=cfg["random_seed"]).reset_index(drop=True)
        frames[split] = df

    if not frames:
        print("\n❌  No data to save.")
        return None

    # 4. Stats
    stats = build_stats(frames)
    print_stats(stats)

    # 5. Debug sample
    if debug and "train" in frames:
        print("\n🔍  Sample rows (train):")
        for _, row in frames["train"].head(3).iterrows():
            print(f"\n  bias_type : {row['bias_type']}")
            print(f"  label     : {row['label']}  ({'biased' if row['label'] else 'unbiased'})")
            print(f"  words     : {row['word_count']}")
            print(f"  text[:120]: {row['text'][:120]}...")

    # 6. Save
    out = config.MBIB_PROCESSED_DIR
    out.mkdir(parents=True, exist_ok=True)

    for split, df in frames.items():
        path = cfg[f"{split}_path"]
        df.to_parquet(path, index=False)
        mb = path.stat().st_size / 1e6
        print(f"\n  ✅  {split:5s}  →  {path.name}  ({len(df):,} rows, {mb:.2f} MB)")

    with open(cfg["stats_path"], "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n  📄  stats  →  {cfg['stats_path'].name}")

    print("\n" + "="*80)
    total = sum(len(df) for df in frames.values())
    print(f"✅  DONE — {total:,} total rows  |  Output: {out}")
    print("="*80)

    return frames


# ─────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Download & preprocess MBIB from HuggingFace"
    )
    # Accept both hyphen and underscore variants
    valid_types = config.MBIB_BIAS_TYPES + [bt.replace("-", "_") for bt in config.MBIB_BIAS_TYPES]
    parser.add_argument(
        "--bias-types", nargs="+", default=None,
        choices=valid_types,
        help="Which bias types to process (default: all 8)",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Print sample rows after processing",
    )
    args = parser.parse_args()

    frames = preprocess_mbib(bias_types=args.bias_types, debug=args.debug)
    return 0 if frames else 1


if __name__ == "__main__":
    sys.exit(main())