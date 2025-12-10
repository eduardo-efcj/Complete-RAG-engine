import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    """
    Implements Multi-Head Self-Attention as described in 'Attention Is All You Need'.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        """
        Args:
            d_model (int): The dimension of the model (embedding size).
            n_heads (int): The number of attention heads.
        
        Raises:
            AssertionError: If d_model is not divisible by n_heads.
        """
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(
        self, 
        Q: torch.Tensor, 
        K: torch.Tensor, 
        V: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes the scaled dot-product attention.

        Args:
            Q (torch.Tensor): Queries tensor of shape (Batch, Heads, Seq_Len, d_k).
            K (torch.Tensor): Keys tensor of shape (Batch, Heads, Seq_Len, d_k).
            V (torch.Tensor): Values tensor of shape (Batch, Heads, Seq_Len, d_k).
            mask (Optional[torch.Tensor]): Mask tensor to filter out positions (0 for mask).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: The output tensor and attention weights.
        """
        d_k = Q.size(-1)
        # Shape: (Batch, Heads, Seq_Len, Seq_Len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        # Shape: (Batch, Heads, Seq_Len, d_k)
        output = torch.matmul(attn_weights, V)
        return output, attn_weights

    def forward(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        v: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass for Multi-Head Attention.

        Args:
            q, k, v (torch.Tensor): Input tensors of shape (Batch, Seq_Len, d_model).
            mask (Optional[torch.Tensor]): Optional mask.

        Returns:
            torch.Tensor: Output tensor of shape (Batch, Seq_Len, d_model).
        """
        batch_size = q.shape[0]
        
        # 1. Linear Projections & Split Heads
        # Reshape to (Batch, Heads, Seq_Len, d_k)
        Q = self.w_q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # 2. Attention Mechanism
        x, _ = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 3. Concatenate and Linear Projection
        # Transpose back to (Batch, Seq_Len, Heads, d_k) -> flatten to (Batch, Seq_Len, d_model)
        x = x.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        return self.w_o(x)

class PositionalEncoding(nn.Module):
    """
    Injects sinusoidal positional encodings into the embeddings.
    """
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Input embeddings of shape (Batch, Seq_Len, d_model).
        Returns:
            torch.Tensor: Embeddings with positional information added.
        """
        # Slice the precomputed matrix to match the current sequence length
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class EncoderLayer(nn.Module):
    """
    A single layer of the Transformer Encoder, consisting of MHA and FFN blocks.
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.mha = MultiHeadAttention(d_model, n_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Sub-layer 1: Attention -> Add & Norm
        attn_out = self.mha(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        
        # Sub-layer 2: Feed Forward -> Add & Norm
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x

class TransformerEncoder(nn.Module):
    """
    Full Transformer Encoder architecture.
    """
    def __init__(
        self, 
        vocab_size: int, 
        d_model: int, 
        n_heads: int, 
        d_ff: int, 
        num_layers: int, 
        max_len: int = 5000, 
        dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)
        
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        self.norm = nn.LayerNorm(d_model)

    def forward(self, src: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            src (torch.Tensor): Input token indices of shape (Batch, Seq_Len).
            mask (Optional[torch.Tensor]): Mask for attention.
        Returns:
            torch.Tensor: Encoded features of shape (Batch, Seq_Len, d_model).
        """
        x = self.embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)
        
        for layer in self.layers:
            x = layer(x, mask)
            
        return self.norm(x)