#!/usr/bin/env python3
"""
Scrape HackerNoon articles from multiple tags to get ~150 articles.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.hackernoon_scraper import HackerNoonScraper
import json

def main():
    # AI-related tags only
    ai_tags = [
        'ai', 'artificial-intelligence', 'machine-learning', 
        'deep-learning', 'neural-networks', 'nlp', 'natural-language-processing',
        'computer-vision', 'reinforcement-learning', 'generative-ai',
        'chatgpt', 'openai', 'llm', 'large-language-models'
    ]
    
    all_articles = []
    articles_per_tag = 12  # ~12 articles per tag to get ~150 total
    
    scraper = HackerNoonScraper(crawl_delay=1.5)
    
    print(f"Scraping AI-related HackerNoon articles from {len(ai_tags)} AI tags...")
    print(f"Target: ~{len(ai_tags) * articles_per_tag} AI articles\n")
    
    for i, tag in enumerate(ai_tags, 1):
        print(f"[{i}/{len(ai_tags)}] Scraping tag: {tag}")
        try:
            articles = scraper.scrape_by_tag(tag, max_articles=articles_per_tag)
            all_articles.extend(articles)
            print(f"  ✓ Got {len(articles)} articles (Total: {len(all_articles)})\n")
        except Exception as e:
            print(f"  ✗ Error: {e}\n")
            continue
        
        # Stop if we have enough
        if len(all_articles) >= 150:
            print(f"Reached target of 150 AI articles!")
            break
    
    # Remove duplicates based on URL
    seen_urls = set()
    unique_articles = []
    for article in all_articles:
        url = article.get('url', '')
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique_articles.append(article)
    
    # Save all articles
    output_dir = Path('data/raw')
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "hackernoon_articles.jsonl"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for article in unique_articles:
            f.write(json.dumps(article, ensure_ascii=False) + '\n')
    
    print(f"\n✅ Successfully scraped {len(unique_articles)} unique AI-related HackerNoon articles")
    print(f"📁 Saved to: {output_file}")
    
    # Show sample
    if unique_articles:
        print(f"\nSample articles:")
        for i, article in enumerate(unique_articles[:5], 1):
            print(f"  {i}. {article['headline'][:60]}...")
            print(f"     Tags: {', '.join(article.get('tags', [])[:3])}")

if __name__ == '__main__':
    main()

