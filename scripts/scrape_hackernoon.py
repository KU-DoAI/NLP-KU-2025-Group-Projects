#!/usr/bin/env python3
"""
Scrape technology articles from HackerNoon.
"""
import argparse
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.data.hackernoon_scraper import HackerNoonScraper
import logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Scrape HackerNoon technology articles')
    parser.add_argument('--output', type=str, default='data/raw/', help='Output directory')
    parser.add_argument('--max-articles', type=int, default=50, help='Maximum articles to scrape')
    parser.add_argument('--tag', type=str, default=None, help='Tag to filter articles (e.g., ai, blockchain, programming)')
    parser.add_argument('--ai-only', action='store_true', help='Scrape only AI-related articles')
    parser.add_argument('--delay', type=float, default=1.0, help='Delay between requests (seconds)')
    args = parser.parse_args()
    
    # Create scraper
    scraper = HackerNoonScraper(crawl_delay=args.delay)
    
    # Scrape and save
    output_dir = Path(args.output)
    
    if args.ai_only:
        # Use AI-only scraping method
        articles = scraper.scrape_ai_only(max_articles=args.max_articles)
        # Save articles
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / "hackernoon_articles.jsonl"
        import json
        with open(output_file, 'w', encoding='utf-8') as f:
            for article in articles:
                f.write(json.dumps(article, ensure_ascii=False) + '\n')
        logger.info(f"Saved {len(articles)} AI articles to {output_file}")
    else:
        articles = scraper.scrape_and_save(
            output_dir=output_dir,
            max_articles=args.max_articles,
            tag=args.tag
        )
    
    print(f"\n✅ Successfully scraped {len(articles)} articles from HackerNoon")
    if articles:
        print(f"\nSample articles:")
        for i, article in enumerate(articles[:3], 1):
            print(f"  {i}. {article['headline'][:60]}...")
            print(f"     URL: {article['url'][:60]}...")
            print(f"     Date: {article['date'][:10]}")
            print()


if __name__ == '__main__':
    main()

