import numpy as np
from typing import List, Tuple, Optional, Union

class VectorStore:
    """
    A lightweight, in-memory vector database using NumPy for Cosine Similarity search.
    """

    def __init__(self) -> None:
        self.vectors: Optional[np.ndarray] = None
        self.documents: List[str] = []

    def normalize(self, v: np.ndarray) -> np.ndarray:
        """
        Normalizes a vector (1D) or a batch of vectors (2D) to unit length (L2 norm).

        Args:
            v (np.ndarray): Input array of shape (D,) or (N, D).

        Returns:
            np.ndarray: Normalized array of the same shape.
        """
        if v.ndim == 1:
            norm = np.linalg.norm(v)
            if norm == 0:
                return v
            return v / norm
        else:
            norm = np.linalg.norm(v, axis=1, keepdims=True)
            norm[norm == 0] = 1.0  # Avoid division by zero
            return v / norm

    def add_documents(self, embeddings: np.ndarray, texts: List[str]) -> None:
        """
        Adds normalized vectors and corresponding text to the store.

        Args:
            embeddings (np.ndarray): Array of shape (Num_Docs, Dim).
            texts (List[str]): List of text strings corresponding to the embeddings.
        """
        norm_embeddings = self.normalize(embeddings)
        
        if self.vectors is None:
            self.vectors = norm_embeddings
        else:
            self.vectors = np.vstack((self.vectors, norm_embeddings))
            
        self.documents.extend(texts)

    def search(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[float, str]]:
        """
        Finds the top-k most similar documents using Dot Product (Cosine Similarity).

        Args:
            query_vector (np.ndarray): The query embedding of shape (Dim,).
            k (int): Number of top results to return.

        Returns:
            List[Tuple[float, str]]: A list of (score, document_text) tuples, sorted descending.
        """
        if self.vectors is None:
            return []

        query = self.normalize(query_vector)
        
        # Ensure dimension alignment for dot product
        # If query is (Dim,), np.dot handles it automatically against (N, Dim)
        if query.ndim == 1:
            scores = np.dot(self.vectors, query)
        else:
            # If query passed as (1, Dim), transpose to (Dim, 1)
            scores = np.dot(self.vectors, query.T)
            
        # Flatten to ensure 1D array for argsort
        scores = scores.flatten()
        
        # Sort indices by score descending
        # [::-1] reverses the array returned by argsort (which is low->high)
        top_indices = np.argsort(scores)[::-1][:k]
        
        results = []
        for idx in top_indices:
            results.append((float(scores[idx]), self.documents[idx]))
        
        return results