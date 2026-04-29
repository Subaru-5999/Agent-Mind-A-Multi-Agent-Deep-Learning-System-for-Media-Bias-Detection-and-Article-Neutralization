"""
Dataset Loader
==============
Loads preprocessed MBIB and Newsroom data into the pipeline.

Usage:
    from data_pipeline.dataset_loader import MBIBLoader, NewsroomLoader

    # Load MBIB test split for evaluation
    loader = MBIBLoader()
    articles = loader.load_split("test", limit=100)

    # Iterate as pipeline-ready dicts
    for article in articles:
        result = pipeline.process_article(article)
"""

import sys
import json
import random
from pathlib import Path
from typing import Generator

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# ─────────────────────────────────────────────────────────────────
# MBIB Loader
# ─────────────────────────────────────────────────────────────────

class MBIBLoader:
    """Load preprocessed MBIB parquet files for pipeline consumption."""

    SPLITS = ("train", "dev", "test")

    def __init__(self):
        self._check_preprocessed()

    # ── public ────────────────────────────────────────────────

    def load_split(
        self,
        split: str = "test",
        bias_types: list[str] | None = None,
        limit: int | None = None,
        shuffle: bool = False,
        seed: int = 42,
    ) -> list[dict]:
        """
        Return a list of pipeline-ready article dicts.

        Each dict has:
            text                : str
            article_id          : str
            ground_truth_label  : int   (0=unbiased, 1=biased)
            bias_type           : str
            metadata            : dict
        """
        assert split in self.SPLITS, f"split must be one of {self.SPLITS}"

        path = config.MBIB_CONFIG[f"{split}_path"]
        df   = pd.read_parquet(path)

        if bias_types:
            df = df[df["bias_type"].isin(bias_types)]

        if shuffle:
            df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

        if limit:
            df = df.head(limit)

        articles = []
        for i, row in df.iterrows():
            articles.append({
                "text":               row["text"],
                "article_id":         f"mbib_{split}_{i}",
                "ground_truth_label": int(row["label"]),
                "bias_type":          row["bias_type"],
                "metadata": {
                    "source":     "mbib",
                    "split":      split,
                    "bias_type":  row["bias_type"],
                    "word_count": int(row.get("word_count", 0)),
                },
            })

        print(f"📚  MBIB {split}: loaded {len(articles):,} articles"
              + (f"  [types: {bias_types}]" if bias_types else ""))
        return articles

    def load_all_splits(self, **kwargs) -> dict[str, list[dict]]:
        """Load train, dev, and test splits."""
        return {s: self.load_split(s, **kwargs) for s in self.SPLITS}

    def iter_split(
        self,
        split: str = "test",
        batch_size: int = 1,
        **kwargs,
    ) -> Generator[list[dict], None, None]:
        """Yield articles in batches (memory-efficient for large splits)."""
        articles = self.load_split(split, **kwargs)
        for i in range(0, len(articles), batch_size):
            yield articles[i : i + batch_size]

    def get_stats(self) -> dict:
        """Return precomputed dataset statistics."""
        path = config.MBIB_CONFIG["stats_path"]
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return {}

    def print_stats(self):
        """Print a brief dataset summary."""
        stats = self.get_stats()
        if not stats:
            print("⚠️  No stats file found. Run preprocess_mbib.py first.")
            return
        print("\nMBIB Dataset Summary")
        print("=" * 60)
        for split, s in stats.items():
            print(f"  {split:5s}  {s['total']:>7,} samples  "
                  f"biased={s['bias_rate']:.0%}  "
                  f"words≈{s['word_count_mean']:.0f}")

    # ── private ───────────────────────────────────────────────

    def _check_preprocessed(self):
        missing = []
        for split in self.SPLITS:
            p = config.MBIB_CONFIG[f"{split}_path"]
            if not p.exists():
                missing.append(str(p))
        if missing:
            print("❌  Preprocessed MBIB files not found:")
            for m in missing:
                print(f"     {m}")
            print("\n   Run first:  python data_pipeline/preprocess_mbib.py")
            raise FileNotFoundError("MBIB data not preprocessed yet.")


# ─────────────────────────────────────────────────────────────────
# Newsroom Loader
# ─────────────────────────────────────────────────────────────────

class NewsroomLoader:
    """Load preprocessed Newsroom parquet files."""

    SPLITS = ("train", "dev", "test")

    def __init__(self):
        self.processed_dir = config.PROCESSED_DATA_DIR / "newsroom"

    def load_split(
        self,
        split: str = "test",
        limit: int | None = None,
        shuffle: bool = False,
        seed: int = 42,
    ) -> list[dict]:
        path = self.processed_dir / f"{split}.parquet"
        if not path.exists():
            print(f"❌  {path} not found.")
            print("   Run: python data_pipeline/preprocess_newsroom.py")
            raise FileNotFoundError(f"Newsroom {split}.parquet missing.")

        df = pd.read_parquet(path)
        if shuffle:
            df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
        if limit:
            df = df.head(limit)

        articles = []
        for i, row in df.iterrows():
            text = row.get("text") or row.get("article") or ""
            articles.append({
                "text":       text,
                "article_id": f"newsroom_{split}_{i}",
                "metadata": {
                    "source":  "newsroom",
                    "split":   split,
                    "title":   row.get("title", ""),
                    "summary": row.get("summary", ""),
                    "density_bin": row.get("density_bin", None),
                },
            })

        print(f"📰  Newsroom {split}: loaded {len(articles):,} articles")
        return articles


# ─────────────────────────────────────────────────────────────────
# Combined loader (MBIB for labels + Newsroom for generation)
# ─────────────────────────────────────────────────────────────────

class CombinedLoader:
    """
    Convenience wrapper that loads MBIB for bias evaluation
    and Newsroom for neutral article generation / testing.
    """

    def __init__(self):
        try:
            self.mbib = MBIBLoader()
        except FileNotFoundError:
            self.mbib = None
            print("⚠️  MBIB not available — run preprocess_mbib.py")

        try:
            self.newsroom = NewsroomLoader()
        except Exception:
            self.newsroom = None
            print("⚠️  Newsroom not available — run preprocess_newsroom.py")

    def evaluation_set(self, limit: int = 200, bias_types=None) -> list[dict]:
        """MBIB test articles — used for pipeline accuracy evaluation."""
        if not self.mbib:
            raise RuntimeError("MBIB not loaded.")
        return self.mbib.load_split("test", limit=limit, bias_types=bias_types, shuffle=True)

    def generation_set(self, limit: int = 100) -> list[dict]:
        """Newsroom test articles — used for neutral-rewrite evaluation."""
        if not self.newsroom:
            raise RuntimeError("Newsroom not loaded.")
        return self.newsroom.load_split("test", limit=limit, shuffle=True)

    def print_status(self):
        print("\nDataset Status")
        print("=" * 40)
        print(f"  MBIB      : {'✅ ready' if self.mbib else '❌ not preprocessed'}")
        print(f"  Newsroom  : {'✅ ready' if self.newsroom else '❌ not preprocessed'}")
        if self.mbib:
            self.mbib.print_stats()


# ─────────────────────────────────────────────────────────────────
# CLI quick-check
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    loader = CombinedLoader()
    loader.print_status()
