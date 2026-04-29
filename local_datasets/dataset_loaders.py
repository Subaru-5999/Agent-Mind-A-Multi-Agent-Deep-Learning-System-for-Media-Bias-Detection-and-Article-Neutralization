"""
Dataset Loaders — datasets/dataset_loaders.py

Unified loaders for all supported bias detection datasets.

Datasets:
    MBIC       — Media Bias Identification Corpus
                 HuggingFace: mediabiasgroup/MBIC
    BABE       — Bias Annotations By Experts
                 HuggingFace: mediabiasgroup/BABE
    Propaganda — SemEval-2020 Task 11 propaganda span detection
                 Download: https://propaganda.math.unipd.it/semeval2020task11/

Usage:
    loader = MBICLoader()
    articles = loader.load(split="test", limit=200)
"""
import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

DATASETS_DIR = Path(__file__).parent


class MBICLoader:
    """
    MBIC — Media Bias Identification Corpus loader.

    Labels: biased (1) / not-biased (0)
    Size:   ~1,700 articles with crowd-sourced annotations
    HF:     mediabiasgroup/MBIC
    """

    DATASET_DIR = DATASETS_DIR / "mbic"

    def load(
        self,
        split: str = "test",
        limit: Optional[int] = None,
        shuffle: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Load MBIC articles.

        Returns:
            List of dicts: {article_id, text, label, source, topic}
        """
        try:
            from datasets import load_dataset
            ds = load_dataset("mediabiasgroup/MBIC", split=split)
            articles = []
            for i, item in enumerate(ds):
                if limit and i >= limit:
                    break
                articles.append({
                    "article_id":          f"mbic_{split}_{i:04d}",
                    "text":                item.get("sentence", ""),
                    "ground_truth_label":  1 if item.get("label") == "Biased" else 0,
                    "source":              item.get("outlet", ""),
                    "topic":               item.get("topic", ""),
                    "dataset":             "mbic",
                })
            return articles
        except ImportError:
            print("  ⚠  datasets library not installed. Run: pip install datasets")
            return self._load_local(split, limit)
        except Exception as e:
            print(f"  ⚠  MBIC load failed: {e}. Checking local cache...")
            return self._load_local(split, limit)

    def _load_local(self, split: str, limit: Optional[int]) -> List[Dict]:
        path = self.DATASET_DIR / f"{split}.jsonl"
        if not path.exists():
            print(f"  ⚠  Local MBIC file not found: {path}")
            return []
        articles = []
        with open(path) as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                try:
                    articles.append(json.loads(line))
                except:
                    pass
        return articles


class BABELoader:
    """
    BABE — Bias Annotations By Experts loader.

    Labels: biased (1) / non-biased (0)
    Size:   ~3,700 sentences annotated by expert journalists
    HF:     mediabiasgroup/BABE
    """

    DATASET_DIR = DATASETS_DIR / "babe"

    def load(
        self,
        split: str = "test",
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Load BABE articles."""
        try:
            from datasets import load_dataset
            ds = load_dataset("mediabiasgroup/BABE", split=split)
            articles = []
            for i, item in enumerate(ds):
                if limit and i >= limit:
                    break
                articles.append({
                    "article_id":         f"babe_{split}_{i:04d}",
                    "text":               item.get("text", ""),
                    "ground_truth_label": 1 if item.get("label") == "Biased" else 0,
                    "outlet":             item.get("outlet", ""),
                    "dataset":            "babe",
                })
            return articles
        except Exception as e:
            print(f"  ⚠  BABE load failed: {e}")
            return self._load_local(split, limit)

    def _load_local(self, split: str, limit: Optional[int]) -> List[Dict]:
        path = self.DATASET_DIR / f"{split}.jsonl"
        if not path.exists():
            print(f"  ⚠  Local BABE file not found: {path}")
            return []
        articles = []
        with open(path) as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                try: articles.append(json.loads(line))
                except: pass
        return articles


class PropagandaLoader:
    """
    SemEval-2020 Task 11 Propaganda Detection loader.

    Purpose: Span-level propaganda technique detection
    Labels:  Article-level: propaganda / non-propaganda
             Span-level:    14 propaganda technique categories
    Download: https://propaganda.math.unipd.it/semeval2020task11/
    """

    DATASET_DIR = DATASETS_DIR / "propaganda"

    def load(
        self,
        split: str = "test",
        limit: Optional[int] = None,
        include_spans: bool = True,
    ) -> List[Dict[str, Any]]:
        """Load propaganda articles with optional span annotations."""
        path = self.DATASET_DIR / f"{split}.jsonl"
        if not path.exists():
            print(f"  ⚠  Propaganda dataset not found at {path}.")
            print("     Download from: https://propaganda.math.unipd.it/semeval2020task11/")
            return []
        articles = []
        with open(path) as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                try:
                    item = json.loads(line)
                    article = {
                        "article_id":         f"prop_{split}_{i:04d}",
                        "text":               item.get("text", ""),
                        "ground_truth_label": item.get("label", 0),
                        "dataset":            "propaganda",
                    }
                    if include_spans:
                        article["gold_spans"] = item.get("spans", [])
                    articles.append(article)
                except:
                    pass
        return articles
