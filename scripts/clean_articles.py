#!/usr/bin/env python3
"""
Clean scraped articles.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.data.cleaner import TextCleaner


def main():
    parser = argparse.ArgumentParser(description='Clean scraped articles')
    parser.add_argument('--input', type=str, default='data/raw/hackernoon_articles.jsonl', help='Input articles file')
    parser.add_argument('--output', type=str, default='data/raw/hackernoon_articles_cleaned.jsonl', help='Output cleaned articles file')
    args = parser.parse_args()
    
    # Load articles
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return
    
    articles = []
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                articles.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Warning: Skipping invalid JSON line: {e}")
                continue
    
    print(f"Loaded {len(articles)} articles")
    
    # Clean articles
    cleaner = TextCleaner()
    print("Cleaning articles...")
    cleaned_articles = cleaner.clean_articles_batch(articles)
    
    # Save cleaned articles
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for article in cleaned_articles:
            f.write(json.dumps(article, ensure_ascii=False) + '\n')
    
    print(f"✅ Cleaned {len(cleaned_articles)} articles")
    print(f"📁 Saved to: {output_path}")
    
    # Show statistics
    if cleaned_articles:
        total_chars = sum(len(a.get('content', '')) for a in cleaned_articles)
        avg_chars = total_chars / len(cleaned_articles) if cleaned_articles else 0
        total_paragraphs = sum(len(a.get('paragraphs', [])) for a in cleaned_articles)
        
        print(f"\nStatistics:")
        print(f"  Total articles: {len(cleaned_articles)}")
        print(f"  Total characters: {total_chars:,}")
        print(f"  Average article length: {avg_chars:.0f} characters")
        print(f"  Total paragraphs: {total_paragraphs}")
        
        # Show sample
        print(f"\nSample cleaned article:")
        sample = cleaned_articles[0]
        print(f"  Headline: {sample.get('headline', 'N/A')[:60]}...")
        print(f"  Content length: {len(sample.get('content', ''))} chars")
        print(f"  Paragraphs: {len(sample.get('paragraphs', []))}")
        if sample.get('paragraphs'):
            print(f"  First paragraph: {sample['paragraphs'][0][:100]}...")

if __name__ == '__main__':
    main()

