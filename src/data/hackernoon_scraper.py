"""
HackerNoon scraper for technology news articles.
"""
import requests
import feedparser
from bs4 import BeautifulSoup
from datetime import datetime
import time
import json
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HackerNoonScraper:
    """Scrapes technology articles from HackerNoon."""
    
    def __init__(self, crawl_delay: float = 1.0):
        self.crawl_delay = crawl_delay
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
    
    def fetch_rss_articles(self, rss_url: str = None, max_articles: Optional[int] = None) -> List[Dict]:
        """Fetch articles from HackerNoon RSS feed."""
        if rss_url is None:
            rss_url = "https://hackernoon.com/feed"
        
        logger.info(f"Fetching HackerNoon RSS feed: {rss_url}")
        feed = feedparser.parse(rss_url)
        articles = []
        
        entries = feed.entries[:max_articles] if max_articles else feed.entries
        
        for entry in tqdm(entries, desc="Processing HackerNoon articles"):
            try:
                article_data = {
                    'url': entry.get('link', ''),
                    'headline': entry.get('title', ''),
                    'date': self._parse_date(entry.get('published', '')),
                    'source': 'HackerNoon',
                    'summary': entry.get('summary', ''),
                    'tags': [tag.get('term', '') for tag in entry.get('tags', [])],
                }
                
                # Fetch full article content
                if article_data['url']:
                    content = self._fetch_article_content(article_data['url'])
                    # Use content if available, otherwise use summary
                    if content:
                        article_data['content'] = content
                    elif article_data.get('summary'):
                        # Use RSS summary as fallback
                        article_data['content'] = article_data['summary']
                    else:
                        # Skip if no content available
                        continue
                    
                    articles.append(article_data)
                    time.sleep(self.crawl_delay)
            except Exception as e:
                logger.warning(f"Error processing article: {e}")
                continue
        
        return articles
    
    def _fetch_article_content(self, url: str) -> Optional[str]:
        """Fetch full article content from HackerNoon URL."""
        try:
            response = self.session.get(url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # HackerNoon article structure - try multiple methods
            article_content = None
            
            # Method 1: Look for article tag
            article_tag = soup.find('article')
            if article_tag:
                # Remove unwanted elements
                for element in article_tag.find_all(['script', 'style', 'nav', 'header', 'footer', 'aside', 'iframe', 'noscript']):
                    element.decompose()
                
                # Get all text content
                paragraphs = article_tag.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li'])
                if paragraphs:
                    text_parts = [p.get_text().strip() for p in paragraphs if p.get_text().strip()]
                    article_content = '\n\n'.join(text_parts)
            
            # Method 2: Look for divs with content-related classes/ids
            if not article_content or len(article_content) < 200:
                for selector in [
                    'div[class*="story"]',
                    'div[class*="article"]',
                    'div[class*="content"]',
                    'div[class*="post"]',
                    'div[id*="content"]',
                    'div[id*="article"]',
                    'div[data-testid*="story"]'
                ]:
                    content_div = soup.select_one(selector)
                    if content_div:
                        for element in content_div.find_all(['script', 'style', 'nav', 'header', 'footer', 'aside', 'iframe']):
                            element.decompose()
                        text = content_div.get_text(separator='\n\n', strip=True)
                        if len(text) > len(article_content or ''):
                            article_content = text
                        break
            
            # Method 3: Look for main tag
            if not article_content or len(article_content) < 200:
                main = soup.find('main')
                if main:
                    for element in main.find_all(['script', 'style', 'nav', 'header', 'footer', 'aside', 'iframe']):
                        element.decompose()
                    article_content = main.get_text(separator='\n\n', strip=True)
            
            # Method 4: Use RSS summary if available and content is too short
            # (This will be handled by the caller)
            
            # Clean up the content
            if article_content:
                # Remove excessive whitespace
                article_content = re.sub(r'\n\s*\n\s*\n+', '\n\n', article_content)
                # Remove URLs (but keep text)
                article_content = re.sub(r'http[s]?://\S+', '', article_content)
                # Remove email addresses
                article_content = re.sub(r'\S+@\S+', '', article_content)
                # Remove common boilerplate
                article_content = re.sub(r'Sign up.*?newsletter', '', article_content, flags=re.IGNORECASE)
                article_content = re.sub(r'Follow us.*?social', '', article_content, flags=re.IGNORECASE)
                # Clean up
                article_content = article_content.strip()
                
                if len(article_content) > 100:  # Lower threshold
                    return article_content
            
            # Fallback: return summary from RSS if available
            return None
        except Exception as e:
            logger.warning(f"Error fetching content from {url}: {e}")
            return None
    
    def _parse_date(self, date_str: str) -> str:
        """Parse date string to ISO format."""
        try:
            if not date_str:
                return datetime.now().isoformat()
            # Try parsing common date formats
            from dateutil import parser
            dt = parser.parse(date_str)
            return dt.isoformat()
        except:
            return datetime.now().isoformat()
    
    def scrape_by_tag(self, tag: str, max_articles: Optional[int] = None) -> List[Dict]:
        """Scrape articles by tag (e.g., 'blockchain', 'ai', 'programming')."""
        rss_url = f"https://hackernoon.com/tagged/{tag}/feed"
        return self.fetch_rss_articles(rss_url, max_articles)
    
    def scrape_latest(self, max_articles: Optional[int] = None) -> List[Dict]:
        """Scrape latest articles from main feed."""
        return self.fetch_rss_articles(max_articles=max_articles)
    
    def scrape_ai_only(self, max_articles: Optional[int] = None) -> List[Dict]:
        """Scrape only AI-related articles from multiple AI tags."""
        ai_tags = [
            'ai', 'artificial-intelligence', 'machine-learning', 
            'deep-learning', 'neural-networks', 'nlp', 'natural-language-processing',
            'computer-vision', 'reinforcement-learning', 'generative-ai'
        ]
        
        all_articles = []
        articles_per_tag = max_articles // len(ai_tags) if max_articles else 15
        
        for tag in ai_tags:
            try:
                articles = self.scrape_by_tag(tag, max_articles=articles_per_tag)
                all_articles.extend(articles)
                if max_articles and len(all_articles) >= max_articles:
                    break
            except Exception as e:
                logger.warning(f"Error scraping tag {tag}: {e}")
                continue
        
        # Remove duplicates
        seen_urls = set()
        unique_articles = []
        for article in all_articles:
            url = article.get('url', '')
            if url and url not in seen_urls:
                seen_urls.add(url)
                unique_articles.append(article)
        
        return unique_articles[:max_articles] if max_articles else unique_articles
    
    def scrape_and_save(self, output_dir: Path, max_articles: Optional[int] = None, tag: str = None):
        """Scrape articles and save to JSONL file."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if tag:
            logger.info(f"Scraping HackerNoon articles tagged '{tag}'...")
            articles = self.scrape_by_tag(tag, max_articles)
        else:
            logger.info("Scraping latest HackerNoon articles...")
            articles = self.scrape_latest(max_articles)
        
        # Save articles
        output_file = output_dir / "hackernoon_articles.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            for article in articles:
                f.write(json.dumps(article, ensure_ascii=False) + '\n')
        
        logger.info(f"Saved {len(articles)} HackerNoon articles to {output_file}")
        return articles

