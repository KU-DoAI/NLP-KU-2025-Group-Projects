#!/usr/bin/env python3
"""
Train BiLSTM QA model using TensorFlow on cleaned HackerNoon articles.
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

import tensorflow as tf
import numpy as np
from src.models.bilstm_qa import BiLSTMQAModel
from src.models.trainer_tf import BiLSTMQATrainer


def build_vocab(articles: list) -> dict:
    """Build vocabulary from articles."""
    vocab = {'<PAD>': 0, '<UNK>': 1}
    idx = 2
    word_counts = {}
    
    for article in articles:
        content = article.get('content', '')
        headline = article.get('headline', '')
        text = content + ' ' + headline
        
        for word in text.lower().split():
            word_counts[word] = word_counts.get(word, 0) + 1
    
    # Add words that appear at least 2 times
    for word, count in word_counts.items():
        if count >= 2 and word not in vocab:
            vocab[word] = idx
            idx += 1
    
    return vocab


def main():
    parser = argparse.ArgumentParser(description='Train BiLSTM QA model with TensorFlow')
    parser.add_argument('--data', type=str, default='data/raw/hackernoon_articles_cleaned.jsonl', help='Cleaned articles file')
    parser.add_argument('--output', type=str, default='models/bilstm_qa/', help='Output directory')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--hidden-dim', type=int, default=256, help='Hidden dimension')
    parser.add_argument('--embedding-dim', type=int, default=300, help='Embedding dimension')
    args = parser.parse_args()
    
    # Load articles
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Data file not found: {data_path}")
        return
    
    articles = []
    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            articles.append(json.loads(line))
    
    print(f"Loaded {len(articles)} cleaned articles")
    
    # Build vocabulary
    print("Building vocabulary...")
    vocab = build_vocab(articles)
    print(f"Vocabulary size: {len(vocab)}")
    
    # Save vocabulary
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'vocab.json', 'w') as f:
        json.dump(vocab, f, indent=2)
    print(f"Saved vocabulary to {output_dir / 'vocab.json'}")
    
    # Create model
    print("Creating BiLSTM QA model...")
    model = BiLSTMQAModel(
        vocab_size=len(vocab),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=2,
        dropout=0.3
    )
    
    # Build model (dummy call to initialize)
    dummy_q = tf.constant([[1, 2, 3]], dtype=tf.int32)
    dummy_p = tf.constant([[1, 2, 3, 4, 5]], dtype=tf.int32)
    _ = model(dummy_q, dummy_p)
    
    print(f"Model created with {model.count_params():,} parameters")
    
    # Create trainer
    trainer = BiLSTMQATrainer(model, vocab)
    
    # Prepare training examples
    print("Preparing training examples...")
    all_examples = trainer.prepare_examples(articles, max_examples_per_article=3)
    print(f"Generated {len(all_examples)} training examples")
    
    if len(all_examples) == 0:
        print("Error: No training examples generated!")
        return
    
    # Split train/val
    split_idx = int(len(all_examples) * 0.9)
    train_examples = all_examples[:split_idx]
    val_examples = all_examples[split_idx:]
    
    print(f"Train examples: {len(train_examples)}, Val examples: {len(val_examples)}")
    
    # Train
    print("\nStarting training...")
    print("=" * 60)
    
    history = trainer.train(
        train_examples,
        val_examples,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )
    
    # Save final model
    final_model_path = output_dir / 'final_model.h5'
    model.save(final_model_path)
    print(f"\n✅ Training complete!")
    print(f"✅ Model saved to: {final_model_path}")
    print(f"✅ Best model saved to: {output_dir / 'best_model.h5'}")


if __name__ == '__main__':
    # Set TensorFlow to use CPU (or GPU if available)
    tf.config.set_visible_devices([], 'GPU')  # Use CPU for compatibility
    main()

