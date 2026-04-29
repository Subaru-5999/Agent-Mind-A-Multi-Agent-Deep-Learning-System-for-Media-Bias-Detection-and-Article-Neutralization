"""Utility functions for the Multi-Agent Bias Detection Framework"""

import json
import logging
import gzip
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

def setup_logger(name: str, log_file: Optional[Path] = None, level: str = "INFO") -> logging.Logger:
    """Set up a logger with console and optional file output."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level.upper()))
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

def save_json(data: Any, filepath: Path, pretty: bool = True) -> None:
    """Save data as JSON file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2 if pretty else None, ensure_ascii=False)

def load_json(filepath: Path) -> Any:
    """Load data from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_jsonl(data: List[Dict], filepath: Path) -> None:
    """Save data as JSONL file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def load_jsonl(filepath: Path) -> List[Dict]:
    """Load data from JSONL file."""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def load_jsonl_gz(filepath: Path, max_items: Optional[int] = None) -> List[Dict]:
    """Load data from gzipped JSONL file."""
    data = []
    with gzip.open(filepath, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_items and i >= max_items:
                break
            if line.strip():
                data.append(json.loads(line))
    return data

def append_jsonl(data: Dict, filepath: Path) -> None:
    """Append a single record to a JSONL file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'a', encoding='utf-8') as f:
        f.write(json.dumps(data, ensure_ascii=False) + '\n')

def clean_text(text: str) -> str:
    """Clean and normalize text."""
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2018', "'").replace('\u2019', "'")
    return text

def truncate_text(text: str, max_length: int = 5000) -> str:
    """Truncate text to maximum length."""
    if len(text) <= max_length:
        return text
    
    truncated = text[:max_length]
    last_period = truncated.rfind('.')
    last_question = truncated.rfind('?')
    last_exclamation = truncated.rfind('!')
    
    break_point = max(last_period, last_question, last_exclamation)
    
    if break_point > max_length * 0.8:
        return truncated[:break_point + 1]
    else:
        return truncated + "..."

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        if end < len(text):
            chunk = text[start:end]
            last_period = chunk.rfind('.')
            if last_period > chunk_size * 0.7:
                end = start + last_period + 1
        
        chunks.append(text[start:end])
        start = end - overlap
    
    return chunks


def extract_json_from_text(text: str) -> Optional[Dict]:
    """
    Extract JSON from text that may contain other content.

    FIX (Issue 3): Added markdown code-block pattern (```json ... ```) as the
    first extraction strategy.  Previously only <answer> / <r> / <o> tags were
    checked, causing silent failures whenever the LLM responded with a fenced
    code block instead of an XML-style tag — which produced all-zero Evidence
    Extraction results and all-50% Quality Verification scores.

    Extraction order (most-specific → least-specific):
      1. ```json ... ```  — fenced code block with explicit language tag
      2. ``` ... ```      — generic fenced code block
      3. <answer> ... </answer>
      4. <r> ... </r>
      5. <o> ... </o>
      6. Bare JSON object regex (last resort)
    """
    patterns = [
        # FIX: markdown fenced code blocks — the most common LLM output format
        r'```json\s*(.*?)```',
        r'```\s*(\{.*?\})\s*```',
        # Original XML-style tag patterns
        r'<answer>(.*?)</answer>',
        r'<r>(.*?)</r>',
        r'<o>(.*?)</o>',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            candidate = match.group(1).strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    # Last resort: find any JSON object in the text.
    # The original regex only matched one level of nesting; this greedy
    # approach handles arrays-of-objects (e.g. evidence_extraction output).
    try:
        # Find the first '{' and match to its closing '}'
        start = text.find('{')
        if start != -1:
            depth = 0
            for i, ch in enumerate(text[start:], start):
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        candidate = text[start:i + 1]
                        return json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        pass

    return None


def get_timestamp() -> str:
    """Get current timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def get_date() -> str:
    """Get current date string."""
    return datetime.now().strftime("%Y-%m-%d")

class Timer:
    """Context manager for timing code execution."""
    
    def __init__(self, name: str = "Operation"):
        self.name = name
        self.start_time = None
        self.elapsed = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        return self
    
    def __exit__(self, *args):
        self.elapsed = (datetime.now() - self.start_time).total_seconds()
    
    def __str__(self):
        return f"{self.name}: {self.elapsed:.2f}s"

def format_agent_output(
    agent_name: str,
    article_id: str,
    output: Any,
    confidence: Optional[float] = None,
    processing_time: Optional[float] = None
) -> Dict:
    """Format agent output in a standardized structure."""
    result = {
        "agent": agent_name,
        "article_id": article_id,
        "timestamp": datetime.now().isoformat(),
        "output": output,
    }
    
    if confidence is not None:
        result["confidence"] = confidence
    
    if processing_time is not None:
        result["processing_time_seconds"] = processing_time
    
    return result

def create_filename(
    prefix: str,
    article_id: Optional[str] = None,
    extension: str = "json",
    include_timestamp: bool = True
) -> str:
    """Create a standardized filename."""
    parts = [prefix]
    
    if article_id:
        parts.append(article_id)
    
    if include_timestamp:
        parts.append(get_timestamp())
    
    filename = "_".join(parts) + f".{extension}"
    return filename