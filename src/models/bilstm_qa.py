"""
BiLSTM-based Question Answering Model using TensorFlow.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model
from typing import Tuple, Optional
import numpy as np


class BiLSTMQAEncoder(layers.Layer):
    """BiLSTM encoder for questions and passages."""
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = layers.Embedding(
            vocab_size,
            embedding_dim,
            mask_zero=True,
            name='embedding'
        )
        
        # BiLSTM layers
        self.bilstm_layers = []
        for i in range(num_layers):
            self.bilstm_layers.append(
                layers.Bidirectional(
                    layers.LSTM(
                        hidden_dim,
                        return_sequences=True,
                        dropout=dropout if i < num_layers - 1 else 0,
                        name=f'bilstm_{i}'
                    )
                )
            )
        
        # Attention pooling
        self.attention_dense = layers.Dense(1, activation='tanh', name='attention')
        self.dropout = layers.Dropout(dropout)
    
    def call(self, inputs: tf.Tensor, training: Optional[bool] = None) -> tf.Tensor:
        """
        Args:
            inputs: [batch_size, seq_len]
        Returns:
            [batch_size, hidden_dim * 2]
        """
        # Embedding
        x = self.embedding(inputs)  # [batch_size, seq_len, embedding_dim]
        x = self.dropout(x, training=training)
        
        # BiLSTM layers
        for bilstm in self.bilstm_layers:
            x = bilstm(x, training=training)  # [batch_size, seq_len, hidden_dim * 2]
        
        # Attention pooling
        attention_scores = self.attention_dense(x)  # [batch_size, seq_len, 1]
        # Squeeze last dimension before softmax to avoid warning
        attention_scores = tf.squeeze(attention_scores, axis=-1)  # [batch_size, seq_len]
        attention_weights = tf.nn.softmax(attention_scores, axis=1)  # [batch_size, seq_len]
        attention_weights = tf.expand_dims(attention_weights, axis=-1)  # [batch_size, seq_len, 1]
        output = tf.reduce_sum(x * attention_weights, axis=1)  # [batch_size, hidden_dim * 2]
        
        # Normalize
        output = tf.nn.l2_normalize(output, axis=1)
        
        return output


class BiLSTMQAModel(Model):
    """Complete BiLSTM QA model for question-answering."""
    
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        max_answer_length: int = 50,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.max_answer_length = max_answer_length
        
        # Question encoder
        self.question_encoder = BiLSTMQAEncoder(
            vocab_size, embedding_dim, hidden_dim, num_layers, dropout,
            name='question_encoder'
        )
        
        # Passage encoder
        self.passage_encoder = BiLSTMQAEncoder(
            vocab_size, embedding_dim, hidden_dim, num_layers, dropout,
            name='passage_encoder'
        )
        
        # Answer span prediction (for extractive QA)
        self.span_start = layers.Dense(1, name='span_start')
        self.span_end = layers.Dense(1, name='span_end')
        
        # Cross-attention for answer extraction
        self.cross_attention = layers.Attention(use_scale=True, name='cross_attention')
        
        # Answer prediction layer
        self.answer_dense = layers.Dense(hidden_dim * 2, activation='tanh', name='answer_dense')
        self.dropout = layers.Dropout(dropout)
    
    def call(
        self,
        question_ids: tf.Tensor,
        passage_ids: tf.Tensor,
        training: Optional[bool] = None
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Args:
            question_ids: [batch_size, q_len]
            passage_ids: [batch_size, p_len]
        Returns:
            start_logits: [batch_size, p_len]
            end_logits: [batch_size, p_len]
        """
        # Encode question and passage
        q_emb = self.question_encoder(question_ids, training=training)  # [batch_size, hidden_dim*2]
        p_emb = self.passage_encoder(passage_ids, training=training)  # [batch_size, hidden_dim*2]
        
        # Get passage sequence representation for span prediction
        p_embedded = self.passage_encoder.embedding(passage_ids)  # [batch_size, p_len, embedding_dim]
        p_sequence = p_embedded
        for bilstm in self.passage_encoder.bilstm_layers:
            p_sequence = bilstm(p_sequence, training=training)  # [batch_size, p_len, hidden_dim*2]
        
        # Cross-attention: attend passage to question
        q_expanded = tf.expand_dims(q_emb, 1)  # [batch_size, 1, hidden_dim*2]
        attended = self.cross_attention([p_sequence, q_expanded], training=training)  # [batch_size, p_len, hidden_dim*2]
        
        # Combine passage and attended features
        combined = tf.concat([p_sequence, attended], axis=-1)  # [batch_size, p_len, hidden_dim*4]
        combined = self.answer_dense(combined)  # [batch_size, p_len, hidden_dim*2]
        combined = self.dropout(combined, training=training)
        
        # Predict start and end positions
        start_logits = self.span_start(combined)  # [batch_size, p_len, 1]
        end_logits = self.span_end(combined)  # [batch_size, p_len, 1]
        
        start_logits = tf.squeeze(start_logits, axis=-1)  # [batch_size, p_len]
        end_logits = tf.squeeze(end_logits, axis=-1)  # [batch_size, p_len]
        
        return start_logits, end_logits
    
    def encode_question(self, question_ids: tf.Tensor) -> tf.Tensor:
        """Encode a question for retrieval."""
        return self.question_encoder(question_ids, training=False)
    
    def encode_passage(self, passage_ids: tf.Tensor) -> tf.Tensor:
        """Encode a passage for retrieval."""
        return self.passage_encoder(passage_ids, training=False)

