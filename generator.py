import requests
from typing import List, Dict, Any, Union

class RAGGenerator:
    """
    A client for interacting with a local LLM server (specifically Ollama).
    """

    def __init__(self, model_name: str = "llama3.2") -> None:
        """
        Args:
            model_name (str): The name of the model installed in Ollama.
        """
        self.model_name = model_name
        self.api_url = "http://localhost:11434/api/generate"

    def generate(self, query: str, context_documents: List[str]) -> str:
        """
        Generates an answer using the LLM based on retrieved context.

        Args:
            query (str): The user's question.
            context_documents (List[str]): A list of retrieved text strings.

        Returns:
            str: The generated response from the LLM.
        """
        context_block = "\n".join(context_documents)
        
        prompt = f"""
        You are a helpful assistant for a fictional story about a quantum computer. Answer the question based ONLY on the following fictional context.
        
        CONTEXT:
        {context_block}
        
        QUESTION:
        {query}
        
        ANSWER:
        """

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False 
        }

        try:
            response = requests.post(self.api_url, json=payload)
            response.raise_for_status()
            data = response.json()
            return str(data.get('response', 'Error: No response field in JSON'))
            
        except requests.exceptions.ConnectionError:
            return "Error: Could not connect to Ollama. Ensure 'ollama serve' is running."
        except Exception as e:
            return f"Error: An unexpected error occurred: {str(e)}"