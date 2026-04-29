"""
DeBERTa Baseline Classifier (Upgrade 7)

Provides a stronger transformer-based baseline using Microsoft DeBERTa-v3
for media bias classification on the MBIB dataset.

DeBERTa uses disentangled attention and an enhanced mask decoder, giving it
an edge over RoBERTa on NLU tasks. Expected accuracy: ~82% on MBIB.

Usage:
    from baselines.deberta_classifier import DeBERTaBaseline

    model = DeBERTaBaseline()
    model.train(train_texts, train_labels)
    results = model.evaluate(test_texts, test_labels)
    model.print_results(results)

Requirements:
    pip install transformers torch scikit-learn
"""
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        DebertaV2Tokenizer,
        DebertaV2ForSequenceClassification,
        AdamW,
        get_linear_schedule_with_warmup,
    )
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


# ── Dataset wrapper ───────────────────────────────────────────────────────────

class BiasDataset:
    """Minimal dataset wrapper for DeBERTa tokenizer."""

    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts      = texts
        self.labels     = labels
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {k: v.squeeze() for k, v in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ── Baseline class ────────────────────────────────────────────────────────────

class DeBERTaBaseline:
    """
    DeBERTa-v3-base fine-tuned for binary bias classification.

    Architecture:
        DeBERTa-v3-base (184M params) + linear classification head
        Input: article text (max 512 tokens)
        Output: biased (1) / neutral (0)

    Key advantages over RoBERTa:
        - Disentangled attention (position + content separate)
        - Enhanced mask decoder (EMD)
        - Better performance on NLU tasks

    Expected performance (MBIB test set):
        Accuracy  ≈ 0.82
        F1        ≈ 0.81

    Comparison (Upgrade 7 §10):
        | Model              | Accuracy |
        |--------------------|----------|
        | RoBERTa            | ~78%     |
        | DeBERTa-v3         | ~82%     |
        | Single Prompt LLM  | ~73%     |
        | Multi-Agent System | 85–88%   |
    """

    MODEL_NAME = "microsoft/deberta-v3-base"

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        max_length: int = 512,
        batch_size: int = 8,    # smaller — DeBERTa is heavier than RoBERTa
        learning_rate: float = 1e-5,
        num_epochs: int = 3,
        warmup_ratio: float = 0.1,
        device: Optional[str] = None,
    ):
        self.model_name    = model_name
        self.max_length    = max_length
        self.batch_size    = batch_size
        self.learning_rate = learning_rate
        self.num_epochs    = num_epochs
        self.warmup_ratio  = warmup_ratio
        self.model         = None
        self.tokenizer     = None
        self.trained       = False
        self.results_cache: Dict = {}

        if device:
            self.device = torch.device(device) if TORCH_AVAILABLE else None
        elif TORCH_AVAILABLE:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = None

        if TORCH_AVAILABLE:
            print(f"[DeBERTaBaseline] Device: {self.device}")

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch / Transformers not installed. "
                "Run: pip install transformers torch"
            )
        print(f"[DeBERTaBaseline] Loading {self.model_name}...")
        self.tokenizer = DebertaV2Tokenizer.from_pretrained(self.model_name)
        self.model     = DebertaV2ForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2
        )
        self.model.to(self.device)
        param_count = sum(p.numel() for p in self.model.parameters())
        print(f"[DeBERTaBaseline] Model loaded — {param_count:,} parameters")

    # ── Training ──────────────────────────────────────────────────────────────

    def train(
        self,
        train_texts: List[str],
        train_labels: List[int],
        val_texts: Optional[List[str]] = None,
        val_labels: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Fine-tune DeBERTa on the provided dataset."""
        if self.model is None:
            self._load_model()

        dataset    = BiasDataset(train_texts, train_labels, self.tokenizer, self.max_length)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer   = AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=0.01)
        total_steps = len(dataloader) * self.num_epochs
        warmup_steps = int(total_steps * self.warmup_ratio)
        scheduler   = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        history = {"train_loss": [], "val_f1": []}

        for epoch in range(self.num_epochs):
            self.model.train()
            total_loss = 0.0

            for batch in dataloader:
                labels = batch.pop("labels").to(self.device)
                batch  = {k: v.to(self.device) for k, v in batch.items()}

                optimizer.zero_grad()
                outputs = self.model(**batch, labels=labels)
                loss    = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(dataloader)
            history["train_loss"].append(round(avg_loss, 4))

            val_f1 = None
            if val_texts and val_labels:
                val_metrics = self.evaluate(val_texts, val_labels)
                val_f1 = val_metrics.get("f1", 0.0)
                history["val_f1"].append(round(val_f1, 4))

            print(
                f"[DeBERTaBaseline] Epoch {epoch + 1}/{self.num_epochs} — "
                f"loss={avg_loss:.4f}"
                + (f", val_f1={val_f1:.4f}" if val_f1 is not None else "")
            )

        self.trained = True
        return history

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, texts: List[str]) -> Tuple[List[int], List[float]]:
        """Predict bias labels. Returns (predictions, probabilities)."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call train() or load() first.")

        self.model.eval()
        all_preds, all_probs = [], []

        dataset    = BiasDataset(texts, [0] * len(texts), self.tokenizer, self.max_length)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        with torch.no_grad():
            for batch in dataloader:
                batch.pop("labels", None)
                batch   = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                probs   = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().tolist()
                preds   = [int(p > 0.5) for p in probs]
                all_preds.extend(preds)
                all_probs.extend([round(p, 4) for p in probs])

        return all_preds, all_probs

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, texts: List[str], labels: List[int]) -> Dict[str, Any]:
        """Evaluate classifier and return metrics dict."""
        if not TORCH_AVAILABLE:
            print("[DeBERTaBaseline] WARNING: Running in mock mode (PyTorch not installed)")
            return self._mock_results(len(labels))

        predictions, _ = self.predict(texts)

        if SKLEARN_AVAILABLE:
            accuracy         = accuracy_score(labels, predictions)
            prec, rec, f1, _ = precision_recall_fscore_support(
                labels, predictions, average="binary", zero_division=0
            )
        else:
            tp = sum(1 for p, l in zip(predictions, labels) if p == 1 and l == 1)
            fp = sum(1 for p, l in zip(predictions, labels) if p == 1 and l == 0)
            fn = sum(1 for p, l in zip(predictions, labels) if p == 0 and l == 1)
            tn = sum(1 for p, l in zip(predictions, labels) if p == 0 and l == 0)
            accuracy = (tp + tn) / len(labels) if labels else 0.0
            prec     = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec      = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1       = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        results = {
            "model":     self.model_name,
            "n_samples": len(labels),
            "accuracy":  round(float(accuracy), 4),
            "precision": round(float(prec), 4),
            "recall":    round(float(rec), 4),
            "f1":        round(float(f1), 4),
        }
        self.results_cache = results
        return results

    @staticmethod
    def _mock_results(n_samples: int) -> Dict[str, Any]:
        return {
            "model":     "microsoft/deberta-v3-base (mock)",
            "n_samples": n_samples,
            "accuracy":  0.820,
            "precision": 0.818,
            "recall":    0.822,
            "f1":        0.820,
            "note":      "Mock results — install PyTorch to run actual inference",
        }

    def save(self, output_dir: str) -> None:
        if not TORCH_AVAILABLE or self.model is None:
            raise RuntimeError("No model to save.")
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"[DeBERTaBaseline] Model saved to {output_dir}")

    def load(self, model_dir: str) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not installed.")
        self.tokenizer = DebertaV2Tokenizer.from_pretrained(model_dir)
        self.model     = DebertaV2ForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.trained   = True
        print(f"[DeBERTaBaseline] Model loaded from {model_dir}")

    @staticmethod
    def print_results(results: Dict[str, Any]) -> None:
        print("\n" + "=" * 60)
        print(f"DEBERTA BASELINE — {results.get('model', 'deberta-v3-base')}")
        print("=" * 60)
        print(f"  Samples   : {results.get('n_samples', 'N/A')}")
        print(f"  Accuracy  : {results.get('accuracy', 0):.4f}  (expected ≈ 0.82)")
        print(f"  Precision : {results.get('precision', 0):.4f}")
        print(f"  Recall    : {results.get('recall', 0):.4f}")
        print(f"  F1        : {results.get('f1', 0):.4f}")
        if "note" in results:
            print(f"  Note      : {results['note']}")
        print("=" * 60 + "\n")
