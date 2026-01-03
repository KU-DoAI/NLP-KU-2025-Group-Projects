"""
Text cleaning and normalization for news articles.
"""
import re
import unicodedata
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class TextCleaner:
    """Cleans and normalizes text from news articles."""
    
    def __init__(self):
        # Common boilerplate patterns
        self.boilerplate_patterns = [
            r'Subscribe.*?newsletter',
            r'Follow us on.*?social media',
            r'Click here.*?subscribe',
            r'Advertisement',
            r'Advert',
            r'Cookie.*?policy',
            r'Privacy.*?policy',
            r'Terms.*?service',
            r'©.*?\d{4}',
            r'All rights reserved',
            r'Share this article',
            r'Related:.*',
            r'Sign up.*?newsletter',
            r'Get.*?delivered.*?inbox',
            r'Read more',
            r'Continue reading',
            r'Previous.*?Next',
            r'About Author',
            r'Comments',
            r'TOPICS',
            r'THIS ARTICLE WAS FEATURED',
            r'Related Stories',
        ]
    
    def clean_article(self, text: str) -> str:
        """Clean a single article text."""
        if not text:
            return ""
        
        # Normalize Unicode
        text = unicodedata.normalize('NFKD', text)
        
        # Remove boilerplate
        for pattern in self.boilerplate_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL)
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Preserve paragraph breaks
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove HTML entities
        text = re.sub(r'&[a-zA-Z]+;', '', text)
        text = re.sub(r'&#\d+;', '', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\'\"]', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def preserve_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs while preserving structure."""
        # Split on double newlines or multiple newlines
        paragraphs = re.split(r'\n\s*\n+', text)
        # Filter out empty paragraphs
        paragraphs = [p.strip() for p in paragraphs if p.strip() and len(p.strip()) > 20]
        return paragraphs
    
    def clean_articles_batch(self, articles: List[Dict]) -> List[Dict]:
        """Clean a batch of articles."""
        cleaned = []
        for article in articles:
            if 'content' in article:
                article['content'] = self.clean_article(article['content'])
                article['paragraphs'] = self.preserve_paragraphs(article['content'])
            cleaned.append(article)
        return cleaned

