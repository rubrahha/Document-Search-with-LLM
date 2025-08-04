import openai
from typing import List, Dict, Optional
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
import os
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLMSummarizer:
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4-turbo-preview"):
        self.client = openai.OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY")
        )
        self.model = model
    
    def chunk_summarize(self, text: str) -> str:
        """Summarize a single chunk (Map stage)"""
        prompt = f"""
        Summarize the following text in 2-3 sentences, preserving key information:
        
        {text}
        
        Summary:
        """
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",  # Use cheaper model for chunk summaries
                messages=[
                    {"role": "system", "content": "You are a precise summarizer."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=150,
                temperature=0.3
            )
            
            return response.choices[0].message.content.strip()
        
        except Exception as e:
            logger.error(f"Chunk summarization failed: {e}")
            return text[:200] + "..."  # Fallback to truncation
    
    def batch_chunk_summarize(self, texts: List[str]) -> List[str]:
        """Summarize multiple chunks in parallel"""
        with ThreadPoolExecutor(max_workers=5) as executor:
            summaries = list(executor.map(self.chunk_summarize, texts))
        
        return summaries
    
    def final_summarize(self, query: str, chunk_summaries: List[str], 
                       titles: List[str], max_length: int = 300) -> str:
        """Create final summary from chunk summaries (Reduce stage)"""
        
        combined_text = "\n\n".join([
            f"Document: {title}\nSummary: {summary}" 
            for title, summary in zip(titles, chunk_summaries)
        ])
        
        prompt = f"""
        Based on the query: "{query}"
        
        Create a coherent summary (≤{max_length} words) from these document excerpts:
        
        {combined_text}
        
        Instructions:
        - Answer the query directly using information from the provided documents
        - Maintain technical accuracy
        - Cite document titles in brackets when referencing specific information
        - Keep the summary concise and well-structured
        - Do not include information not present in the documents
        
        Summary:
        """
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system", 
                        "content": "You are a precise academic summarizer who only uses provided information."
                    },
                    {"role": "user", "content": prompt}
                ],
                max_tokens=max_length * 2,  # Account for tokens vs words
                temperature=0.3
            )
            
            return response.choices[0].message.content.strip()
        
        except Exception as e:
            logger.error(f"Final summarization failed: {e}")
            return "Summary generation failed. Please try again."
    
    def summarize_search_results(self, query: str, search_results: List[Dict], 
                                max_length: int = 300) -> Dict:
        """Complete map-reduce summarization pipeline"""
        logger.info(f"Summarizing {len(search_results)} documents for query: {query}")
        
        # Extract texts and titles
        texts = [result['text'] for result in search_results]
        titles = [result.get('title', 'Untitled') for result in search_results]
        
        # Map stage: Summarize each chunk
        logger.info("Starting chunk summarization...")
        chunk_summaries = self.batch_chunk_summarize(texts)
        
        # Reduce stage: Create final summary
        logger.info("Creating final summary...")
        final_summary = self.final_summarize(query, chunk_summaries, titles, max_length)
        
        return {
            'query': query,
            'final_summary': final_summary,
            'chunk_summaries': chunk_summaries,
            'source_documents': len(search_results),
            'titles': titles
        }

# Example usage
if __name__ == "__main__":
    # Test summarization
    summarizer = LLMSummarizer()
    
    # Mock search results
    search_results = [
        {
            'text': 'Machine learning is a subset of artificial intelligence...',
            'title': 'Introduction to ML',
            'score': 0.9
        }
    ]
    
    result = summarizer.summarize_search_results(
        "What is machine learning?", 
        search_results, 
        max_length=200
    )
    
    print("Final Summary:")
    print(result['final_summary'])
