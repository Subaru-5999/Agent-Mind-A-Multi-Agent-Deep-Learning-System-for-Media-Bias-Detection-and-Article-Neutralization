"""
Configuration — MAPBD v5.0
Multi-Agent Political Bias Detection — MLNLP submission build.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()

# ── Newsroom dataset path ─────────────────────────────────────────────────────
# Set the NEWSROOM_PATH environment variable to your local copy.
# The old hardcoded Windows path (E:\all projects\...) has been removed.
# The system gracefully degrades to None when the variable is absent.
_newsroom_env = os.getenv("NEWSROOM_PATH", "")
NEWSROOM_BASE_PATH = _newsroom_env if _newsroom_env else None

# ── Directory layout ──────────────────────────────────────────────────────────
DATA_DIR           = PROJECT_ROOT / "data"
RAW_DATA_DIR       = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PIPELINE_DIR       = PROJECT_ROOT / "pipeline"
EVALUATION_DIR     = PROJECT_ROOT / "evaluation"
OUTPUTS_DIR        = PROJECT_ROOT / "outputs"
RESULTS_DIR        = OUTPUTS_DIR / "results"
METRICS_DIR        = OUTPUTS_DIR / "metrics"
FIGURES_DIR        = OUTPUTS_DIR / "figures"
PREDICTIONS_DIR    = OUTPUTS_DIR / "predictions"
CACHE_DIR          = PROJECT_ROOT / "cache"
LOGS_DIR           = OUTPUTS_DIR / "logs"
CHECKPOINTS_DIR    = PROJECT_ROOT / "checkpoints"
DATASETS_DIR       = PROJECT_ROOT / "datasets"
EXPERIMENTS_DIR    = PROJECT_ROOT / "experiments"

for _d in [
    DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
    OUTPUTS_DIR, RESULTS_DIR, METRICS_DIR, FIGURES_DIR,
    PREDICTIONS_DIR, CACHE_DIR, LOGS_DIR, CHECKPOINTS_DIR,
    DATASETS_DIR, EXPERIMENTS_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)

KB_DEFINITIONS_PATH = PROJECT_ROOT / "knowledge" / "bias_definitions.json"
KB_EXAMPLES_PATH    = PROJECT_ROOT / "knowledge" / "bias_examples.json"

# ── LLM model assignment ──────────────────────────────────────────────────────
# 8B models are used for reasoning-critical roles.
# 3B models handle tasks where the retry + fallback parser covers failures.
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

MODELS = {
    "preprocessing":        "llama3.2:3b",
    "bias_detection":       "llama3.1:8b",
    "evidence_extraction":  "llama3.2:3b",
    "framing_analysis":     "llama3.2:3b",
    "scoring":              "llama3.1:8b",
    "consensus":            "llama3.1:8b",
    "neutral_rewrite":      "llama3.2:3b",
    "quality_verification": "llama3.1:8b",
}

GPU_CONFIG = {
    "enable_gpu": True, "num_gpu": 1,
    "gpu_memory_fraction": 0.8, "num_threads": 8,
    "batch_size": 1, "context_length": 4096,
}

PERFORMANCE_CONFIG = {
    "enable_caching":   True,
    "cache_dir":        CACHE_DIR / "llm_responses",
    "stream_responses": True,
    "timeout":          120,
    "max_retries":      2,
    # When True, agents that emit structured output pass ``format="json"``
    # to Ollama so the LLM is constrained to syntactically valid JSON.
    # This eliminates the need for brace-repair / regex-fallback code in
    # the JSON extraction path. Opt-in because:
    #   (a) it invalidates every cached LLM response (the cache key now
    #       includes ``format=json`` so the agents will reissue all prompts)
    #   (b) older Ollama versions (< 0.1.32) silently ignore the flag
    #   (c) some models refuse to answer when forced to JSON on unrelated
    #       prompts — the system-prompt must already imply JSON output.
    # Override at runtime via the ``MAPBD_OLLAMA_JSON`` environment variable.
    "use_ollama_json_format": os.getenv("MAPBD_OLLAMA_JSON", "0") == "1",
}


# ── Learned consensus gate (opt-in) ─────────────────────────────────────────
# When ``enabled=True`` and ``model_path`` points at a valid .joblib file
# trained by ``training/train_learned_consensus.py``, the ConsensusEngine
# replaces its hand-tuned strong-biased fast-path + debate-routing band
# with a calibrated logistic-regression classifier's P(biased) and
# learned ``(p_low, p_high)`` thresholds. Tier-A / Tier-B hard neutral
# veto and the single-agent short-circuit are preserved.
LEARNED_CONSENSUS_CONFIG = {
    "enabled":    os.getenv("MAPBD_LEARNED_CONSENSUS", "0") == "1",
    # Default path; the CLI flag ``--learned-consensus MODEL`` in
    # run_v5_cold.py can override.
    "model_path": os.getenv(
        "MAPBD_LEARNED_CONSENSUS_MODEL",
        str(PROJECT_ROOT / "outputs" / "benchmark" / "v1"
            / "models" / "learned_consensus.joblib"),
    ),
}

(CACHE_DIR / "llm_responses").mkdir(parents=True, exist_ok=True)
RESEARCH_CONFIG = {"random_seed": 42}

MBIB_RAW_DIR       = RAW_DATA_DIR / "mbib"
MBIB_PROCESSED_DIR = PROCESSED_DATA_DIR / "mbib"
MBIB_CACHE_DIR     = MBIB_RAW_DIR / "hf_cache"

MBIB_BIAS_TYPES = [
    "cognitive-bias", "fake-news", "gender-bias", "hate-speech",
    "linguistic-bias", "political-bias", "racial-bias", "text-level-bias",
]

MBIB_CONFIG = {
    "hf_repo":     "mediabiasgroup/mbib-base",
    "bias_types":  MBIB_BIAS_TYPES,
    "min_words":   5, "max_words": 2500,
    "train_ratio": 0.80, "dev_ratio": 0.10, "test_ratio": 0.10,
    "random_seed": 42,
    "train_path":  MBIB_PROCESSED_DIR / "train.parquet",
    "dev_path":    MBIB_PROCESSED_DIR / "dev.parquet",
    "test_path":   MBIB_PROCESSED_DIR / "test.parquet",
    "stats_path":  MBIB_PROCESSED_DIR / "stats.json",
}

for _d in [MBIB_RAW_DIR, MBIB_PROCESSED_DIR, MBIB_CACHE_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

NEWSROOM_CONFIG = {
    "train_path": Path(NEWSROOM_BASE_PATH) / "train.jsonl.gz" if NEWSROOM_BASE_PATH else None,
    "dev_path":   Path(NEWSROOM_BASE_PATH) / "dev.jsonl.gz"   if NEWSROOM_BASE_PATH else None,
    "test_path":  Path(NEWSROOM_BASE_PATH) / "test.jsonl.gz"  if NEWSROOM_BASE_PATH else None,
    "min_words": 150, "max_words": 2500,
    "enable_quality_filter": False,
    "min_quality_score": 2.0,
    "debug_sample_size": 5,
}

BATCH_CONFIG = {
    "batch_size": 5, "save_every": 50,
    "request_delay": 2, "enable_resume": True,
}

LOGGING_CONFIG = {"level": "INFO"}
BIAS_CATEGORIES = {
    "loaded_language": {"description": "Emotionally charged words"},
    "name_calling":    {"description": "Negative labeling"},
}
OUTPUT_FILES = {"bias_detection": "bias_detection_results.jsonl"}
SAVE_CONFIG  = {
    "save_individual_json": False, "save_jsonl": True,
    "pretty_print": False, "include_timestamps": True,
}
