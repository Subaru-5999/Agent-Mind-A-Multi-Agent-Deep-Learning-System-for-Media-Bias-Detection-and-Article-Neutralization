"""
Newsroom Dataset Preprocessing - FIXED VERSION
Maintains official train/dev/test splits - NO RANDOM RE-SPLITTING

FIXES:
- Optional quality filtering (disabled by default)
- Better error handling and debugging
- Shows sample articles to understand data structure
- Handles missing fields gracefully
"""
import sys
import gzip
import json
import random
from pathlib import Path
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

def inspect_sample_articles(split_path, num_samples=5):
    """Inspect sample articles to understand data structure."""
    print(f"\n🔍 Inspecting {num_samples} sample articles from {split_path.name}...")
    samples = []
    
    with gzip.open(split_path, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break
            try:
                article = json.loads(line)
                samples.append(article)
            except Exception as e:
                print(f"   ⚠️  Error reading line {i}: {e}")
                continue
    
    if samples:
        print(f"\n   Sample article keys: {list(samples[0].keys())}")
        print(f"\n   Field analysis:")
        
        # Check common fields
        for field in ['text', 'title', 'summary', 'density_bin', 'compression_bin', 'coverage_bin']:
            count = sum(1 for s in samples if field in s)
            if count > 0:
                sample_value = samples[0].get(field, 'N/A')
                if isinstance(sample_value, str):
                    sample_value = sample_value[:100] + '...' if len(sample_value) > 100 else sample_value
                print(f"   - {field}: {count}/{num_samples} articles have this field")
                print(f"     Example: {sample_value}")
        
        # Check word counts
        word_counts = [len(s.get('text', '').split()) for s in samples]
        if word_counts:
            print(f"\n   Word counts in samples: {word_counts}")
            print(f"   Average: {sum(word_counts)/len(word_counts):.0f} words")
    
    return samples

def load_newsroom_split(split_path, max_items=None):
    """Load Newsroom split from gzipped JSONL."""
    articles = []
    skipped_quality = 0
    skipped_wordcount = 0
    total_processed = 0
    
    enable_quality_filter = config.NEWSROOM_CONFIG.get('enable_quality_filter', False)
    min_quality = config.NEWSROOM_CONFIG['min_quality_score']
    
    with gzip.open(split_path, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(tqdm(f, desc=f"Loading {split_path.name}")):
            if max_items and i >= max_items * 2:
                break
            
            try:
                article = json.loads(line)
                total_processed += 1
                
                # Optional quality filter
                if enable_quality_filter:
                    density = article.get('density_bin', None)
                    if density is None or density < min_quality:
                        skipped_quality += 1
                        continue
                
                # Word count pre-filter (loose check)
                text = article.get('text', '')
                word_count = len(text.split())
                
                if word_count < config.NEWSROOM_CONFIG['min_words']:
                    skipped_wordcount += 1
                    continue
                
                articles.append(article)
                
                if max_items and len(articles) >= max_items:
                    break
                    
            except Exception as e:
                if i < 10:  # Only show first few errors
                    print(f"   ⚠️  Error on line {i}: {e}")
                continue
    
    print(f"\n   📊 Processing statistics:")
    print(f"   - Total processed: {total_processed:,}")
    print(f"   - Passed filters: {len(articles):,}")
    print(f"   - Skipped (quality): {skipped_quality:,}")
    print(f"   - Skipped (word count): {skipped_wordcount:,}")
    
    return articles

def preprocess_newsroom():
    """Preprocess Newsroom dataset."""
    print("="*80)
    print("NEWSROOM PREPROCESSING - FIXED VERSION")
    print("="*80)
    print(f"Seed: {config.RESEARCH_CONFIG['random_seed']}")
    print(f"Quality filter: {'ENABLED' if config.NEWSROOM_CONFIG.get('enable_quality_filter') else 'DISABLED'}")
    print(f"Min words: {config.NEWSROOM_CONFIG['min_words']}")
    print(f"Max words: {config.NEWSROOM_CONFIG['max_words']}")
    
    random.seed(config.RESEARCH_CONFIG['random_seed'])
    output_dir = config.PROCESSED_DATA_DIR / "newsroom"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for split in ['train', 'dev', 'test']:
        split_path = config.NEWSROOM_CONFIG[f'{split}_path']
        
        if not split_path or not split_path.exists():
            print(f"\n⚠️  {split.upper()} not found: {split_path}")
            continue
        
        print(f"\n{'='*80}")
        print(f"📂 Processing {split.upper()}...")
        print(f"{'='*80}")
        
        # Inspect samples first
        if config.NEWSROOM_CONFIG.get('debug_sample_size', 0) > 0:
            inspect_sample_articles(split_path, config.NEWSROOM_CONFIG['debug_sample_size'])
        
        # Load articles
        raw_articles = load_newsroom_split(split_path)
        
        if not raw_articles:
            print(f"\n❌ ERROR: No articles loaded for {split}!")
            print(f"   This likely means:")
            print(f"   1. The quality filter is too strict (try setting enable_quality_filter=False)")
            print(f"   2. The min_words threshold is too high (current: {config.NEWSROOM_CONFIG['min_words']})")
            print(f"   3. The data format doesn't match expectations")
            continue
        
        # Convert to unified schema
        processed = []
        for i, article in enumerate(raw_articles):
            text = article.get('text', '')
            original_words = len(text.split())
            
            # Filter by word count (exact check)
            if original_words < config.NEWSROOM_CONFIG['min_words']:
                continue
            
            # Truncate if needed
            if original_words > config.NEWSROOM_CONFIG['max_words']:
                text = ' '.join(text.split()[:config.NEWSROOM_CONFIG['max_words']])
            
            # Recalculate word count AFTER truncation
            actual_words = len(text.split())
            
            processed.append({
                'article_id': f'newsroom_{split}_{i:06d}',
                'text': text,
                'target_label': None,
                'split': split,
                'dataset': 'newsroom',
                'metadata': {
                    'title': article.get('title'),
                    'summary': article.get('summary'),
                    'density_bin': article.get('density_bin'),
                    'compression_bin': article.get('compression_bin'),
                    'coverage_bin': article.get('coverage_bin'),
                    'word_count': actual_words,  # ✅ CORRECT: Actual stored count
                    'original_word_count': original_words,  # Optional: keep original for reference
                }
            })
        
        # Save as Parquet
        if processed:
            df = pd.DataFrame(processed)
            output_path = output_dir / f"{split}.parquet"
            df.to_parquet(output_path, compression='snappy', index=False)
            
            file_size_mb = output_path.stat().st_size / 1024 / 1024
            
            print(f"\n✅ SUCCESS!")
            print(f"   ✓ Saved {len(processed):,} articles to {split}.parquet")
            print(f"   ✓ File size: {file_size_mb:.2f} MB")
            
            # Show word count statistics
            word_counts = [item['metadata']['word_count'] for item in processed]
            print(f"\n   📊 Word count statistics:")
            print(f"   - Min: {min(word_counts)}")
            print(f"   - Max: {max(word_counts)}")
            print(f"   - Average: {sum(word_counts)/len(word_counts):.0f}")
        else:
            print(f"\n❌ ERROR: No articles passed final processing for {split}!")
    
    print(f"\n{'='*80}")
    print("✅ PREPROCESSING COMPLETE")
    print(f"{'='*80}\n")

if __name__ == "__main__":
    preprocess_newsroom()
