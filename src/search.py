import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from elasticsearch import Elasticsearch
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DualStageRetriever:
    def __init__(self, 
                 embedding_model: str = "intfloat/e5-large-v2",
                 es_host: str = "localhost:9200"):
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # Initialize Elasticsearch
        try:
            self.es = Elasticsearch([es_host])
        except Exception as e:
            logger.warning(f"Elasticsearch not available: {e}")
            self.es = None
        
        # FAISS index
        self.faiss_index = None
        self.doc_embeddings = None
        self.doc_metadata = None
    
    def build_embeddings(self, df: pd.DataFrame, save_path: str = "models/"):
        """Build and save embeddings for documents"""
        logger.info(f"Computing embeddings for {len(df)} documents...")
        
        texts = df['text'].tolist()
        embeddings = self.embedding_model.encode(
            texts, 
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=32
        )
        
        # Build FAISS index
        self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)
        self.faiss_index.add(embeddings.astype('float32'))
        
        # Save embeddings and metadata
        np.save(f"{save_path}/embeddings.npy", embeddings)
        df.to_parquet(f"{save_path}/metadata.parquet", index=False)
        faiss.write_index(self.faiss_index, f"{save_path}/faiss.index")
        
        self.doc_metadata = df
        logger.info("Embeddings built and saved successfully")
    
    def load_embeddings(self, model_path: str = "models/"):
        """Load pre-computed embeddings"""
        try:
            self.faiss_index = faiss.read_index(f"{model_path}/faiss.index")
            self.doc_metadata = pd.read_parquet(f"{model_path}/metadata.parquet")
            logger.info("Embeddings loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embeddings: {e}")
    
    def bm25_search(self, query: str, top_k: int = 200) -> List[int]:
        """Stage 1: BM25 lexical search using Elasticsearch"""
        if not self.es:
            # Fallback: return all indices if ES not available
            return list(range(min(top_k, len(self.doc_metadata))))
        
        try:
            response = self.es.search(
                index="documents",
                body={
                    "query": {"match": {"text": query}},
                    "size": top_k,
                    "_source": False
                }
            )
            
            return [int(hit["_id"]) for hit in response["hits"]["hits"]]
        
        except Exception as e:
            logger.warning(f"BM25 search failed: {e}")
            return list(range(min(top_k, len(self.doc_metadata))))
    
    def dense_search(self, query: str, candidate_ids: List[int], top_n: int = 10) -> List[Dict]:
        """Stage 2: Dense embedding search"""
        if self.faiss_index is None:
            logger.error("FAISS index not loaded")
            return []
        
        # Encode query
        query_embedding = self.embedding_model.encode(
            [query], 
            normalize_embeddings=True
        ).astype('float32')
        
        # Search in FAISS
        if candidate_ids:
            # Filter by candidate IDs (simplified approach)
            scores, indices = self.faiss_index.search(query_embedding, top_n * 3)
            indices = [idx for idx in indices[0] if idx in candidate_ids][:top_n]
            scores = scores[0][:len(indices)]
        else:
            scores, indices = self.faiss_index.search(query_embedding, top_n)
            indices = indices[0]
            scores = scores[0]
        
        # Prepare results
        results = []
        for idx, score in zip(indices, scores):
            if idx < len(self.doc_metadata):
                doc = self.doc_metadata.iloc[idx].to_dict()
                doc['score'] = float(score)
                doc['index'] = int(idx)
                results.append(doc)
        
        return results
    
    def search(self, query: str, top_n: int = 10, bm25_k: int = 200) -> List[Dict]:
        """Complete dual-stage search"""
        logger.info(f"Searching for: {query}")
        
        # Stage 1: BM25
        candidate_ids = self.bm25_search(query, bm25_k)
        logger.info(f"BM25 returned {len(candidate_ids)} candidates")
        
        # Stage 2: Dense reranking
        results = self.dense_search(query, candidate_ids, top_n)
        logger.info(f"Returning {len(results)} results")
        
        return results

# Example usage
if __name__ == "__main__":
    # Load processed data
    df = pd.read_parquet('data/processed_chunks.parquet')
    
    # Initialize retriever
    retriever = DualStageRetriever()
    
    # Build or load embeddings
    retriever.build_embeddings(df)
    
    # Test search
    results = retriever.search("machine learning algorithms", top_n=5)
    for i, result in enumerate(results):
        print(f"{i+1}. {result['title']} (Score: {result['score']:.3f})")
