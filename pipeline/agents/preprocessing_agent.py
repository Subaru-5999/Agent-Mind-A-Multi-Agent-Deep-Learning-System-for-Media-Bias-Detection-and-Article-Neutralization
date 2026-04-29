"""Preprocessing Agent"""
import sys
from pathlib import Path
from typing import Dict, Any, List

sys.path.append(str(Path(__file__).parent.parent))
from agents.base_agent import BaseAgent
from utils.common import clean_text, truncate_text, chunk_text

class PreprocessingAgent(BaseAgent):
    """Agent responsible for preprocessing articles before analysis."""
    
    def __init__(self, model: str, ollama_host: str = "http://localhost:11434", **kwargs):
        super().__init__(name="PreprocessingAgent", model=model, ollama_host=ollama_host, **kwargs)
        self.max_length = 5000
        self.min_length = 100
        self.chunk_size = 1000
        self.chunk_overlap = 200
    
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Preprocess article text."""
        self.validate_input(input_data, ['text'])
        
        article_text = input_data['text']
        article_id = input_data.get('article_id', 'unknown')
        
        cleaned = clean_text(article_text)
        is_truncated = False
        if len(cleaned) > self.max_length:
            cleaned = truncate_text(cleaned, self.max_length)
            is_truncated = True
        
        chunks = chunk_text(cleaned, self.chunk_size, self.chunk_overlap) if len(cleaned) > self.chunk_size else [cleaned]
        
        return {
            'article_id': article_id,
            'original_text': article_text,
            'cleaned_text': cleaned,
            'chunks': chunks,
            'word_count': len(cleaned.split()),
            'char_count': len(cleaned),
            'is_truncated': is_truncated,
            'metadata': input_data.get('metadata', {}),
            'confidence': 1.0,
        }
