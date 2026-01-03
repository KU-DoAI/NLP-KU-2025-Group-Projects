"""
TensorFlow trainer for BiLSTM QA model.
"""
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy
import numpy as np
from typing import List, Dict, Tuple
import json
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


class QADatasetTF:
    """TensorFlow dataset for QA training."""
    
    def __init__(self, examples: List[Dict], vocab: Dict[str, int], max_q_len: int = 64, max_p_len: int = 384):
        self.examples = examples
        self.vocab = vocab
        self.max_q_len = max_q_len
        self.max_p_len = max_p_len
    
    def __len__(self):
        return len(self.examples)
    
    def _tokenize(self, text: str, max_len: int) -> np.ndarray:
        """Tokenize text to IDs."""
        tokens = text.lower().split()[:max_len]
        ids = [self.vocab.get(t, 1) for t in tokens]  # 1 = UNK, 0 = PAD
        ids = ids + [0] * (max_len - len(ids))
        return np.array(ids, dtype=np.int32)
    
    def __getitem__(self, idx):
        ex = self.examples[idx]
        question = ex['question']
        passage = ex['passage']
        start_pos = ex['start_pos']
        end_pos = ex['end_pos']
        
        q_ids = self._tokenize(question, self.max_q_len)
        p_ids = self._tokenize(passage, self.max_p_len)
        
        # Ensure positions are valid
        p_tokens = passage.split()
        start_pos = min(start_pos, len(p_tokens) - 1)
        end_pos = min(end_pos, len(p_tokens) - 1)
        if start_pos > end_pos:
            end_pos = start_pos
        
        return {
            'question_ids': q_ids,
            'passage_ids': p_ids,
            'start_pos': start_pos,
            'end_pos': end_pos
        }


class BiLSTMQATrainer:
    """Trainer for BiLSTM QA model using TensorFlow."""
    
    def __init__(
        self,
        model,
        vocab: Dict[str, int],
        device: str = '/CPU:0'
    ):
        self.model = model
        self.vocab = vocab
        self.device = device
    
    def prepare_examples(
        self,
        articles: List[Dict],
        max_examples_per_article: int = 3
    ) -> List[Dict]:
        """Prepare training examples from articles."""
        examples = []
        
        for article in articles:
            headline = article.get('headline', '')
            content = article.get('content', '')
            paragraphs = article.get('paragraphs', [])
            
            if not content or len(content) < 100:
                continue
            
            # Generate questions from headlines
            questions = []
            
            # Question 1: What is the article about?
            if headline:
                questions.append(f"What is the article about {headline.lower()}?")
            
            # Question 2: Extract key terms and create questions
            headline_words = headline.lower().split()
            if len(headline_words) > 3:
                key_term = headline_words[0] if headline_words[0] not in ['how', 'what', 'why', 'when', 'where'] else headline_words[1]
                questions.append(f"What does the article say about {key_term}?")
            
            # Question 3: Use headline as question if it's already a question
            if '?' in headline:
                questions.append(headline)
            
            # Find answers in content
            for question in questions[:max_examples_per_article]:
                # Try to find answer span in content
                content_lower = content.lower()
                question_lower = question.lower()
                
                # Extract key terms from question
                q_words = set(question_lower.split())
                content_words = content_lower.split()
                
                # Find best matching passage
                best_start = 0
                best_end = min(50, len(content_words))
                best_score = 0
                
                # Slide window to find best match
                for start in range(0, len(content_words) - 20, 10):
                    end = min(start + 50, len(content_words))
                    window_words = set(content_words[start:end])
                    overlap = len(q_words & window_words)
                    if overlap > best_score:
                        best_score = overlap
                        best_start = start
                        best_end = end
                
                if best_score > 0:
                    examples.append({
                        'question': question,
                        'passage': content,
                        'start_pos': best_start,
                        'end_pos': best_end,
                        'answer': ' '.join(content_words[best_start:best_end])
                    })
        
        return examples
    
    def create_dataset(self, examples: List[Dict], batch_size: int = 16, shuffle: bool = True):
        """Create TensorFlow dataset."""
        dataset = QADatasetTF(examples, self.vocab)
        
        def generator():
            indices = list(range(len(examples)))
            if shuffle:
                np.random.shuffle(indices)
            for idx in indices:
                data = dataset[idx]
                # Return as tuple: (inputs, targets)
                inputs = (data['question_ids'], data['passage_ids'])
                targets = (data['start_pos'], data['end_pos'])
                yield inputs, targets
        
        output_signature = (
            (
                tf.TensorSpec(shape=(64,), dtype=tf.int32),
                tf.TensorSpec(shape=(384,), dtype=tf.int32)
            ),
            (
                tf.TensorSpec(shape=(), dtype=tf.int32),
                tf.TensorSpec(shape=(), dtype=tf.int32)
            )
        )
        
        ds = tf.data.Dataset.from_generator(generator, output_signature=output_signature)
        ds = ds.batch(batch_size)
        ds = ds.prefetch(tf.data.AUTOTUNE)
        
        return ds
    
    def train(
        self,
        train_examples: List[Dict],
        val_examples: List[Dict],
        epochs: int = 10,
        batch_size: int = 16,
        learning_rate: float = 0.001
    ):
        """Train the model."""
        # Create datasets
        train_ds = self.create_dataset(train_examples, batch_size=batch_size, shuffle=True)
        val_ds = self.create_dataset(val_examples, batch_size=batch_size, shuffle=False) if val_examples else None
        
        # Custom loss function
        def qa_loss(y_true, y_pred):
            start_true, end_true = y_true[0], y_true[1]
            start_pred, end_pred = y_pred[0], y_pred[1]
            
            # Convert positions to one-hot for sparse categorical crossentropy
            batch_size = tf.shape(start_pred)[0]
            p_len = tf.shape(start_pred)[1]
            
            # Create sparse targets
            start_loss = tf.keras.losses.sparse_categorical_crossentropy(
                start_true, start_pred, from_logits=True
            )
            end_loss = tf.keras.losses.sparse_categorical_crossentropy(
                end_true, end_pred, from_logits=True
            )
            
            return (start_loss + end_loss) / 2
        
        # Compile model with custom training step
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=qa_loss,
            metrics=['accuracy']
        )
        
        # Callbacks
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                'models/bilstm_qa/best_model.h5',
                save_best_only=True,
                monitor='val_loss' if val_examples else 'loss',
                verbose=1
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss' if val_examples else 'loss',
                patience=3,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if val_examples else 'loss',
                factor=0.5,
                patience=2,
                min_lr=1e-6
            )
        ]
        
        # Custom training loop
        @tf.function
        def train_step(question_ids, passage_ids, start_pos, end_pos):
            with tf.GradientTape() as tape:
                start_logits, end_logits = self.model(question_ids, passage_ids, training=True)
                
                # Calculate loss
                start_loss = tf.keras.losses.sparse_categorical_crossentropy(
                    start_pos, start_logits, from_logits=True
                )
                end_loss = tf.keras.losses.sparse_categorical_crossentropy(
                    end_pos, end_logits, from_logits=True
                )
                loss = (tf.reduce_mean(start_loss) + tf.reduce_mean(end_loss)) / 2
            
            gradients = tape.gradient(loss, self.model.trainable_variables)
            self.model.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
            
            return loss, start_logits, end_logits
        
        # Training loop
        best_val_loss = float('inf')
        history = {'loss': [], 'val_loss': []}
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            
            # Train
            train_losses = []
            for batch in tqdm(train_ds, desc="Training"):
                (q_ids, p_ids), (start_pos, end_pos) = batch
                loss, _, _ = train_step(q_ids, p_ids, start_pos, end_pos)
                train_losses.append(loss.numpy())
            
            avg_train_loss = np.mean(train_losses)
            history['loss'].append(avg_train_loss)
            print(f"Train loss: {avg_train_loss:.4f}")
            
            # Validate
            if val_ds:
                val_losses = []
                for batch in val_ds:
                    (q_ids, p_ids), (start_pos, end_pos) = batch
                    start_logits, end_logits = self.model(q_ids, p_ids, training=False)
                    start_loss = tf.keras.losses.sparse_categorical_crossentropy(
                        start_pos, start_logits, from_logits=True
                    )
                    end_loss = tf.keras.losses.sparse_categorical_crossentropy(
                        end_pos, end_logits, from_logits=True
                    )
                    loss = (tf.reduce_mean(start_loss) + tf.reduce_mean(end_loss)) / 2
                    val_losses.append(loss.numpy())
                
                avg_val_loss = np.mean(val_losses)
                history['val_loss'].append(avg_val_loss)
                print(f"Val loss: {avg_val_loss:.4f}")
                
                # Save best model
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    self.model.save('models/bilstm_qa/best_model.h5')
                    print(f"✓ Saved best model (val_loss: {avg_val_loss:.4f})")
            else:
                # Save if no validation
                if avg_train_loss < best_val_loss:
                    best_val_loss = avg_train_loss
                    self.model.save('models/bilstm_qa/best_model.h5')
        
        return history

