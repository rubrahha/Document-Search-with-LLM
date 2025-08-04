Clone this repo and set up your environment:

bash
git clone <your_repo_url>
cd document-search-llm
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
Get your OpenAI API key and put it in a .env file:

text
OPENAI_API_KEY=sk-xxxxxx
Prepare your data (adjust sample or plug in your own corpus):

bash
python src/data_prep.py
Build the search index:

bash
python src/search.py
Run the backend server (FastAPI):

bash
cd src/app
uvicorn main:app --reload
Optional: Use the simple web interface (Streamlit):

bash
cd src/app
streamlit run streamlit_app.py
🗂️ Folder Structure
text
document-search-llm/
├── src/
│   ├── data_prep.py         # Clean & chunk data
│   ├── search.py            # Dual-stage retrieval (BM25 + embeddings)
│   ├── summarize.py         # LLM summarization
│   ├── app/
│       ├── main.py          # FastAPI backend
│       └── streamlit_app.py # Streamlit frontend (optional)
├── data/
├── models/
├── requirements.txt
├── README.md
└── .env
🛠️ How It Works
Prep and clean your dataset: Remove noise, chunk into pieces, store with metadata.

Search: Fast lexical search (BM25/Elasticsearch) narrows candidates. Then, semantic rerank with embeddings (Sentence Transformers + FAISS) for top results.

Summarize: Retrieved docs are summarized with an LLM (e.g. GPT-4) using a map-reduce approach (first summarize pieces, then combine).

API & Interface: FastAPI backend and optional Streamlit web UI for easy querying and summaries.

💡 Tips for Your Data
Place your own .csv/.json/txt in data/

Adjust src/data_prep.py to match your file format

🐞 Troubleshooting
API Key error? Double-check .env

Elasticsearch not running? BM25 will default to fallback

Summarizer slow? Try using fewer docs or a shorter summary length

Still stuck? Check Python version (3.8+), reinstall dependencies

📋 Example API Calls
/search:
Send a POST request with JSON:

json
{ "query": "latest machine learning techniques", "top_n": 5 }
/summarize:
Send a POST request with JSON:

json
{ "query": "latest machine learning techniques", "top_n": 5, "max_length": 200 }