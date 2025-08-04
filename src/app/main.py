from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from search import DualStageRetriever
from summarize import LLMSummarizer
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Document Search & Summarization API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for loaded models
retriever = None
summarizer = None

# Pydantic models
class SearchRequest(BaseModel):
    query: str
    top_n: int = 10

class SummarizeRequest(BaseModel):
    query: str
    top_n: int = 10
    max_length: int = 300

class SearchResponse(BaseModel):
    query: str
    results: List[dict]
    total_found: int

class SummaryResponse(BaseModel):
    query: str
    summary: str
    source_count: int
    sources: List[str]

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    global retriever, summarizer
    
    logger.info("Loading models...")
    
    # Initialize retriever
    retriever = DualStageRetriever()
    
    try:
        # Try to load pre-computed embeddings
        retriever.load_embeddings("models/")
        logger.info("Loaded existing embeddings")
    except:
        logger.warning("No existing embeddings found")
        # You might want to build embeddings here
        # if you have processed data available
    
    # Initialize summarizer
    summarizer = LLMSummarizer()
    
    logger.info("Models loaded successfully")

@app.get("/")
async def root():
    return {"message": "Document Search & Summarization API", "version": "1.0.0"}

@app.post("/search", response_model=SearchResponse)
async def search_documents(request: SearchRequest):
    """Search for relevant documents"""
    if not retriever:
        raise HTTPException(status_code=503, detail="Search service not available")
    
    try:
        results = retriever.search(request.query, top_n=request.top_n)
        
        return SearchResponse(
            query=request.query,
            results=results,
            total_found=len(results)
        )
    
    except Exception as e:
        logger.error(f"Search failed: {e}")
        raise HTTPException(status_code=500, detail="Search failed")

@app.post("/summarize", response_model=SummaryResponse)
async def summarize_documents(request: SummarizeRequest):
    """Search and summarize documents"""
    if not retriever or not summarizer:
        raise HTTPException(status_code=503, detail="Services not available")
    
    try:
        # Search for documents
        search_results = retriever.search(request.query, top_n=request.top_n)
        
        if not search_results:
            raise HTTPException(status_code=404, detail="No relevant documents found")
        
        # Summarize results
        summary_result = summarizer.summarize_search_results(
            request.query, 
            search_results, 
            max_length=request.max_length
        )
        
        return SummaryResponse(
            query=request.query,
            summary=summary_result['final_summary'],
            source_count=summary_result['source_documents'],
            sources=summary_result['titles']
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Summarization failed: {e}")
        raise HTTPException(status_code=500, detail="Summarization failed")

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "retriever_loaded": retriever is not None,
        "summarizer_loaded": summarizer is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
