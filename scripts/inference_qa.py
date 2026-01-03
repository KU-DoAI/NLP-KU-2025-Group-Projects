#!/usr/bin/env python3
"""
Inference script for BiLSTM QA model - ask questions and get answers.
"""
import argparse
import json
import tensorflow as tf
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.models.bilstm_qa import BiLSTMQAModel


def load_vocab(vocab_path: Path) -> dict:
    """Load vocabulary."""
    with open(vocab_path, 'r') as f:
        return json.load(f)


def tokenize_text(text: str, vocab: dict, max_len: int) -> np.ndarray:
    """Tokenize text to IDs."""
    tokens = text.lower().split()[:max_len]
    ids = [vocab.get(t, 1) for t in tokens]  # 1 = UNK, 0 = PAD
    ids = ids + [0] * (max_len - len(ids))
    return np.array(ids, dtype=np.int32)


def find_answer_span(passage: str, start_logits: np.ndarray, end_logits: np.ndarray, max_length: int = 50) -> tuple:
    """Find best answer span from logits."""
    passage_tokens = passage.split()
    passage_len = len(passage_tokens)
    
    # Ensure logits match passage length
    if len(start_logits) > passage_len:
        start_logits = start_logits[:passage_len]
        end_logits = end_logits[:passage_len]
    elif len(start_logits) < passage_len:
        # Pad if needed
        pad_len = passage_len - len(start_logits)
        start_logits = np.pad(start_logits, (0, pad_len), constant_values=-1e9)
        end_logits = np.pad(end_logits, (0, pad_len), constant_values=-1e9)
    
    # Get probabilities using softmax
    start_probs = tf.nn.softmax(start_logits).numpy()
    end_probs = tf.nn.softmax(end_logits).numpy()
    
    # Find best valid span
    best_score = -float('inf')
    best_start = 0
    best_end = 0
    
    for start in range(min(passage_len, len(start_probs))):
        for end in range(start, min(start + max_length, passage_len, len(end_probs))):
            score = start_probs[start] * end_probs[end]
            if score > best_score:
                best_score = score
                best_start = start
                best_end = end
    
    # Extract answer
    if best_start < passage_len and best_end < passage_len and best_start <= best_end:
        answer_tokens = passage_tokens[best_start:best_end+1]
        answer = ' '.join(answer_tokens)
        confidence = float(best_score)
    else:
        answer = ""
        confidence = 0.0
    
    return answer, confidence, best_start, best_end


def main():
    parser = argparse.ArgumentParser(description='QA Inference - Ask questions and get answers')
    parser.add_argument('--model', type=str, default='models/bilstm_qa/best_model.h5', help='Model path')
    parser.add_argument('--vocab', type=str, default='models/bilstm_qa/vocab.json', help='Vocabulary path')
    parser.add_argument('--data', type=str, default='data/raw/hackernoon_articles_cleaned.jsonl', help='Articles file')
    parser.add_argument('--question', type=str, required=True, help='Question to ask')
    parser.add_argument('--max-passages', type=int, default=5, help='Max passages to check')
    args = parser.parse_args()
    
    # Load vocabulary
    print("Loading vocabulary...")
    vocab = load_vocab(Path(args.vocab))
    print(f"Vocabulary size: {len(vocab)}")
    
    # Load model with custom objects
    print("Loading model...")
    try:
        # Try loading directly
        model = tf.keras.models.load_model(Path(args.model))
    except:
        # If that fails, we need to rebuild the model architecture
        print("Rebuilding model architecture...")
        from src.models.bilstm_qa import BiLSTMQAModel
        model = BiLSTMQAModel(
            vocab_size=len(vocab),
            embedding_dim=300,
            hidden_dim=256,
            num_layers=2,
            dropout=0.3
        )
        # Build model
        dummy_q = tf.constant([[1, 2, 3]], dtype=tf.int32)
        dummy_p = tf.constant([[1, 2, 3, 4, 5]], dtype=tf.int32)
        _ = model(dummy_q, dummy_p)
        # Load weights
        model.load_weights(Path(args.model))
    
    print("Model loaded successfully!")
    
    # Load articles
    print(f"\nLoading articles from {args.data}...")
    articles = []
    with open(args.data, 'r', encoding='utf-8') as f:
        for line in f:
            articles.append(json.loads(line))
    
    print(f"Loaded {len(articles)} articles")
    
    # Tokenize question
    question = args.question
    question_ids = tokenize_text(question, vocab, max_len=64)
    question_ids = tf.expand_dims(tf.constant(question_ids), 0)  # Add batch dimension
    
    print(f"\n{'='*70}")
    print(f"Question: {question}")
    print(f"{'='*70}\n")
    
    # Search through articles
    best_answer = None
    best_confidence = 0.0
    best_article = None
    best_passage = None
    
    print(f"Searching through {min(args.max_passages, len(articles))} articles...\n")
    
    for i, article in enumerate(articles[:args.max_passages], 1):
        content = article.get('content', '')
        headline = article.get('headline', '')
        
        if not content or len(content) < 100:
            continue
        
        # Use first part of content as passage (or full content if short)
        passage = content[:2000] if len(content) > 2000 else content
        
        # Tokenize passage
        passage_ids = tokenize_text(passage, vocab, max_len=384)
        passage_ids = tf.expand_dims(tf.constant(passage_ids), 0)  # Add batch dimension
        
        # Get predictions
        start_logits, end_logits = model(question_ids, passage_ids, training=False)
        
        # Convert to numpy and handle batch dimension
        start_logits = start_logits.numpy()[0]  # Remove batch dim: [p_len]
        end_logits = end_logits.numpy()[0]  # Remove batch dim: [p_len]
        
        # Find answer span
        answer, confidence, start_idx, end_idx = find_answer_span(
            passage, 
            start_logits, 
            end_logits
        )
        
        print(f"Article {i}: {headline[:60]}...")
        print(f"  Confidence: {confidence:.4f}")
        if answer:
            print(f"  Answer: {answer[:100]}...")
        print()
        
        if confidence > best_confidence:
            best_confidence = confidence
            best_answer = answer
            best_article = article
            best_passage = passage
    
    # Display best answer
    print(f"{'='*70}")
    print("BEST ANSWER")
    print(f"{'='*70}")
    
    if best_answer and best_confidence > 0.01:
        print(f"\nAnswer: {best_answer}")
        print(f"Confidence: {best_confidence:.4f}")
        if best_article:
            print(f"\nSource Article:")
            print(f"  Headline: {best_article.get('headline', 'N/A')}")
            print(f"  URL: {best_article.get('url', 'N/A')[:60]}...")
            print(f"  Date: {best_article.get('date', 'N/A')[:10]}")
    else:
        print("\nAnswer: not found")
        print(f"Confidence: {best_confidence:.4f}")
        print("(Confidence too low or no suitable answer found)")


if __name__ == '__main__':
    main()

