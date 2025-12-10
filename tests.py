import unittest
import torch
import numpy as np
import math
from model import TransformerEncoder, MultiHeadAttention
from vector_store import VectorStore

class TestTransformerSystem(unittest.TestCase):
    
    def setUp(self):
        """Runs before every test. Useful for setting up common resources."""
        # Set seeds for reproducibility during tests
        torch.manual_seed(42)
        np.random.seed(42)

    def test_attention_mechanism_shapes(self):
        """Verifies that MHA preserves the correct tensor shapes."""
        d_model = 128
        n_heads = 8
        batch_size = 2
        seq_len = 10
        
        mha = MultiHeadAttention(d_model, n_heads)
        x = torch.randn(batch_size, seq_len, d_model)
        
        # Self-attention: Q, K, V are all the same 'x'
        output, _ = mha.scaled_dot_product_attention(
            mha.w_q(x).view(batch_size, -1, n_heads, d_model // n_heads).transpose(1, 2),
            mha.w_k(x).view(batch_size, -1, n_heads, d_model // n_heads).transpose(1, 2),
            mha.w_v(x).view(batch_size, -1, n_heads, d_model // n_heads).transpose(1, 2)
        )
        
        # Expected output shape from the internal attention mechanism
        expected_shape = (batch_size, n_heads, seq_len, d_model // n_heads)
        self.assertEqual(output.shape, expected_shape, f"Expected {expected_shape}, got {output.shape}")

    def test_transformer_encoder_forward_pass(self):
        """Validates the end-to-end forward pass of the Transformer Encoder."""
        vocab_size = 100
        d_model = 64
        n_heads = 4
        d_ff = 128
        num_layers = 2
        
        model = TransformerEncoder(vocab_size, d_model, n_heads, d_ff, num_layers)
        
        # Input tokens (Batch=1, Seq=5)
        src = torch.randint(0, vocab_size, (1, 5))
        output = model(src)
        
        # The output should maintain the sequence length and model dimension
        self.assertEqual(output.shape, (1, 5, d_model))

    def test_vector_store_exact_match(self):
        """Tests if the vector store can retrieve an exact match correctly."""
        store = VectorStore()
        dim = 64
        
        # Create a specific target vector
        target_vec = np.zeros(dim)
        target_vec[0] = 1.0  # Unit vector on first dimension
        
        # Create a noise vector
        noise_vec = np.zeros(dim)
        noise_vec[1] = 1.0  # Unit vector on second dimension (orthogonal)
        
        texts = ["Target Doc", "Noise Doc"]
        # Stack them into a matrix
        embeddings = np.vstack((target_vec, noise_vec))
        
        store.add_documents(embeddings, texts)
        
        # Search for the target vector
        results = store.search(target_vec, k=1)
        
        # Validate results
        self.assertTrue(len(results) > 0, "Vector store returned no results.")
        best_score, best_text = results[0]
        
        self.assertEqual(best_text, "Target Doc", "Retriever failed to find the exact match.")
        self.assertAlmostEqual(best_score, 1.0, places=5, msg="Cosine similarity for exact match should be 1.0")

    def test_vector_store_normalization(self):
        """Tests that the vector store handles un-normalized inputs gracefully."""
        store = VectorStore()
        
        # Create a large vector (Magnitude > 1)
        large_vec = np.array([10.0, 0.0])
        texts = ["Large Vector Doc"]
        
        # Add it (The store should normalize it internally)
        store.add_documents(large_vec.reshape(1, 2), texts)
        
        # Search using a smaller version of the same vector
        query = np.array([1.0, 0.0])
        results = store.search(query, k=1)
        
        score, _ = results[0]
        self.assertAlmostEqual(score, 1.0, places=5, msg="Normalization failed: Large vector didn't match its unit query.")

if __name__ == "__main__":
    unittest.main()