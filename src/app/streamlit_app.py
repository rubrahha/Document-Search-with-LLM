import streamlit as st
import requests
import json
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from search import DualStageRetriever
from summarize import LLMSummarizer
import pandas as pd

# Configure page
st.set_page_config(
    page_title="Document Search & Summarization",
    page_icon="🔍",
    layout="wide"
)

# Initialize session state
if 'search_results' not in st.session_state:
    st.session_state.search_results = []
if 'query_history' not in st.session_state:
    st.session_state.query_history = []

# Load models (cached)
@st.cache_resource
def load_models():
    retriever = DualStageRetriever()
    try:
        retriever.load_embeddings("models/")
        st.success("✅ Search engine loaded successfully")
    except:
        st.error("❌ Could not load search index")
        return None, None
    
    summarizer = LLMSummarizer()
    return retriever, summarizer

# Main app
def main():
    st.title("🔍 Document Search & Summarization")
    st.markdown("---")
    
    # Load models
    retriever, summarizer = load_models()
    
    if not retriever:
        st.error("Search service unavailable. Please check your setup.")
        return
    
    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Search parameters
        st.subheader("Search Settings")
        top_n = st.slider("Number of results", 1, 20, 10)
        
        # Summary parameters
        st.subheader("Summary Settings")
        max_length = st.slider("Summary length (words)", 100, 500, 300)
        
        # Query history
        st.subheader("📝 Query History")
        if st.session_state.query_history:
            for i, past_query in enumerate(reversed(st.session_state.query_history[-5:])):
                if st.button(f"🔄 {past_query[:30]}...", key=f"history_{i}"):
                    st.session_state.current_query = past_query
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Query input
        query = st.text_input(
            "Enter your search query:",
            placeholder="e.g., What are the latest developments in machine learning?",
            key="query_input"
        )
        
        # Action buttons
        button_col1, button_col2 = st.columns(2)
        
        with button_col1:
            search_clicked = st.button("🔍 Search Documents", type="primary")
        
        with button_col2:
            summarize_clicked = st.button("📝 Search & Summarize", type="secondary")
    
    # Process query
    if (search_clicked or summarize_clicked) and query:
        # Add to history
        if query not in st.session_state.query_history:
            st.session_state.query_history.append(query)
        
        with st.spinner("Searching documents..."):
            try:
                # Search documents
                results = retriever.search(query, top_n=top_n)
                st.session_state.search_results = results
                
                if not results:
                    st.warning("No relevant documents found.")
                    return
                
                # Display search results
                st.subheader(f"🔍 Search Results ({len(results)} found)")
                
                for i, result in enumerate(results):
                    with st.expander(f"📄 {result.get('title', 'Untitled')} (Score: {result['score']:.3f})"):
                        st.write(f"**Author:** {result.get('author', 'Unknown')}")
                        st.write(f"**Date:** {result.get('date', 'Unknown')}")
                        st.write(f"**Source:** {result.get('source', 'Unknown')}")
                        st.write("**Content:**")
                        st.write(result['text'][:500] + "..." if len(result['text']) > 500 else result['text'])
                
                # Generate summary if requested
                if summarize_clicked:
                    st.markdown("---")
                    with st.spinner("Generating summary..."):
                        try:
                            summary_result = summarizer.summarize_search_results(
                                query, results, max_length=max_length
                            )
                            
                            st.subheader("📋 Summary")
                            st.write(summary_result['final_summary'])
                            
                            # Summary metadata
                            with st.expander("📊 Summary Details"):
                                st.write(f"**Sources used:** {summary_result['source_documents']}")
                                st.write("**Source documents:**")
                                for title in summary_result['titles']:
                                    st.write(f"• {title}")
                        
                        except Exception as e:
                            st.error(f"Summarization failed: {str(e)}")
            
            except Exception as e:
                st.error(f"Search failed: {str(e)}")
    
    # Display usage statistics
    with col2:
        st.subheader("📊 Statistics")
        
        # Query stats
        if st.session_state.query_history:
            st.metric("Total Queries", len(st.session_state.query_history))
        
        # Current results stats
        if st.session_state.search_results:
            st.metric("Current Results", len(st.session_state.search_results))
            
            # Score distribution
            scores = [r['score'] for r in st.session_state.search_results]
            st.write("**Score Distribution:**")
            st.bar_chart(pd.DataFrame({'scores': scores}))

if __name__ == "__main__":
    main()
