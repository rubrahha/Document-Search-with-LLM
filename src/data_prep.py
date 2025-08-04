import pandas as pd
import numpy as np
import re
import json
from pathlib import Path
from typing import List, Dict
from bs4 import BeautifulSoup
import hashlib

class DocumentProcessor:
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def clean_text(self, text: str) -> str:
        """Clean and preprocess text"""
        # Remove HTML/LaTeX
        soup = BeautifulSoup(text, 'html.parser')
        text = soup.get_text()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def chunk_text(self, text: str, metadata: Dict) -> List[Dict]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.chunk_size - self.overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            chunk_id = hashlib.md5(chunk_text.encode()).hexdigest()[:12]
            
            chunks.append({
                'id': chunk_id,
                'text': chunk_text,
                'chunk_index': len(chunks),
                'start_word': i,
                'end_word': min(i + self.chunk_size, len(words)),
                **metadata
            })
        
        return chunks
    
    def process_documents(self, documents: List[Dict]) -> pd.DataFrame:
        """Process a list of documents into chunks"""
        all_chunks = []
        
        for doc in documents:
            # Clean text
            clean_text = self.clean_text(doc['content'])
            
            # Create metadata
            metadata = {
                'title': doc.get('title', ''),
                'author': doc.get('author', ''),
                'date': doc.get('date', ''),
                'url': doc.get('url', ''),
                'source': doc.get('source', '')
            }
            
            # Create chunks
            chunks = self.chunk_text(clean_text, metadata)
            all_chunks.extend(chunks)
        
        return pd.DataFrame(all_chunks)

# Example usage
if __name__ == "__main__":
    # Sample documents - replace with your corpus
    sample_docs = [
        {
            'title': 'Machine Learning Basics',
            'content': 'Machine learning is a subset of artificial intelligence...',
            'author': 'John Doe',
            'date': '2024-01-01',
            'source': 'arxiv'
        }
    ]
    
    processor = DocumentProcessor()
    df = processor.process_documents(sample_docs)
    
    # Save processed data
    df.to_parquet('data/processed_chunks.parquet', index=False)
    print(f"Processed {len(df)} chunks")
