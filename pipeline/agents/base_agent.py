"""Base Agent Class for Multi-Agent Bias Detection Framework"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from ollama import Client
import sys
import json
import hashlib
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from utils.common import Timer, format_agent_output, setup_logger

# Pull timeout from config; plumbed into ollama.Client to prevent indefinite hangs.
try:
    import config as _project_config
    _OLLAMA_TIMEOUT = float(_project_config.PERFORMANCE_CONFIG.get("timeout", 120))
except Exception:
    _OLLAMA_TIMEOUT = 120.0


class BaseAgent(ABC):
    """Abstract base class for all agents in the framework."""

    def __init__(self, name: str, model: str, ollama_host: str = "http://localhost:11434",
                 logger=None, cache_dir: Optional[Path] = None, enable_cache: bool = True):
        self.name = name
        self.model = model
        self.ollama_host = ollama_host
        # Blocker fix: pass timeout to Ollama client so stuck generations
        # raise an exception instead of blocking the whole pipeline.
        self.client = Client(host=ollama_host, timeout=_OLLAMA_TIMEOUT)
        self.logger = logger or setup_logger(name)
        self.enable_cache = enable_cache

        # Set up cache directory
        if cache_dir:
            self.cache_dir = Path(cache_dir) / name
        else:
            # Default: project_root/cache/llm_responses/<AgentName>
            self.cache_dir = Path(__file__).parent.parent.parent / "cache" / "llm_responses" / name
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Resolve the Ollama JSON-format flag once at construction time
        # rather than re-reading config on every LLM call. Agents that emit
        # structured output should pass ``response_format=self.json_format``
        # to generate / generate_streaming.
        try:
            self.json_format: Optional[str] = (
                "json"
                if _project_config.PERFORMANCE_CONFIG.get(
                    "use_ollama_json_format", False)
                else None
            )
        except Exception:
            self.json_format = None

        self.logger.info(f"Initialized {name} with model {model}")

    # ── Caching helpers ──────────────────────────────────────────────────────

    def _cache_key(self, prompt: str, system_prompt: Optional[str], temperature: float,
                   num_predict: int = 1024,
                   response_format: Optional[str] = None) -> str:
        """Generate a unique cache key for a given request.

        ``response_format`` must participate in the key: two requests with
        identical prompts but different Ollama ``format`` settings can
        produce legitimately different outputs (strict JSON vs free text),
        and a shared cache entry would then return the wrong shape.
        """
        raw = (f"{self.model}|{system_prompt or ''}|{prompt}|{temperature}"
               f"|{num_predict}|fmt={response_format or 'free'}")
        return hashlib.md5(raw.encode()).hexdigest()

    def _load_cache(self, key: str) -> Optional[str]:
        """Return cached response if it exists, else None."""
        if not self.enable_cache:
            return None
        path = self.cache_dir / f"{key}.txt"
        if path.exists():
            self.logger.debug(f"Cache HIT: {key}")
            return path.read_text(encoding="utf-8")
        return None

    def _save_cache(self, key: str, response: str) -> None:
        """Save a response to the cache."""
        if not self.enable_cache:
            return
        path = self.cache_dir / f"{key}.txt"
        path.write_text(response, encoding="utf-8")

    # ── Generation ───────────────────────────────────────────────────────────

    def generate(self, prompt: str, system_prompt: Optional[str] = None,
                 temperature: float = 0.7, num_predict: int = 1024,
                 response_format: Optional[str] = None) -> str:
        """Generate text using the Ollama model (with caching).

        ``response_format='json'`` activates Ollama's strict-JSON output
        mode. When set, the model is constrained to emit syntactically
        valid JSON so the downstream extractor never has to repair braces
        or strip stray prose. Leave it as ``None`` (default) to preserve
        legacy free-text behaviour.
        """
        key = self._cache_key(prompt, system_prompt, temperature, num_predict,
                              response_format=response_format)
        cached = self._load_cache(key)
        if cached is not None:
            return cached

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        chat_kwargs = dict(
            model=self.model,
            messages=messages,
            options={"temperature": temperature, "num_predict": num_predict},
        )
        if response_format:
            chat_kwargs["format"] = response_format

        try:
            response = self.client.chat(**chat_kwargs)
            result = response["message"]["content"]
            self._save_cache(key, result)
            return result
        except Exception as e:
            self.logger.error(f"Generation error: {str(e)}")
            raise

    def generate_streaming(self, prompt: str, system_prompt: Optional[str] = None,
                           temperature: float = 0.7, num_predict: int = 1024,
                           response_format: Optional[str] = None) -> str:
        """Generate text using streaming (with caching).

        See :meth:`generate` for the ``response_format`` semantics.
        """
        key = self._cache_key(prompt, system_prompt, temperature, num_predict,
                              response_format=response_format)
        cached = self._load_cache(key)
        if cached is not None:
            return cached

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        chat_kwargs = dict(
            model=self.model,
            messages=messages,
            stream=True,
            options={"temperature": temperature, "num_predict": num_predict},
        )
        if response_format:
            chat_kwargs["format"] = response_format

        full_response = ""
        try:
            stream = self.client.chat(**chat_kwargs)
            for chunk in stream:
                if "message" in chunk and "content" in chunk["message"]:
                    full_response += chunk["message"]["content"]
            self._save_cache(key, full_response)
            return full_response
        except Exception as e:
            self.logger.error(f"Streaming generation error: {str(e)}")
            raise

    # ── Abstract interface ───────────────────────────────────────────────────

    @abstractmethod
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process input data and return results. Must be implemented by subclasses."""
        pass

    # ── Helpers ──────────────────────────────────────────────────────────────

    def run(self, input_data: Dict[str, Any], article_id: Optional[str] = None) -> Dict[str, Any]:
        """Execute the agent's processing with timing and formatting."""
        self.logger.info(f"Starting processing for {article_id or 'unknown article'}")

        with Timer(f"{self.name} processing") as timer:
            try:
                result = self.process(input_data)
                formatted = format_agent_output(
                    agent_name=self.name,
                    article_id=article_id or input_data.get("article_id", "unknown"),
                    output=result,
                    confidence=result.get("confidence"),
                    processing_time=timer.elapsed,
                )
                self.logger.info(
                    f"Completed processing in {timer.elapsed:.2f}s "
                    f"(confidence: {result.get('confidence', 'N/A')})"
                )
                return formatted
            except Exception as e:
                self.logger.error(f"Processing failed: {str(e)}")
                raise

    def validate_input(self, input_data: Dict[str, Any], required_fields: list) -> bool:
        """Validate that input data contains required fields."""
        missing = [f for f in required_fields if f not in input_data]
        if missing:
            msg = f"Missing required fields: {', '.join(missing)}"
            self.logger.error(msg)
            raise ValueError(msg)
        return True