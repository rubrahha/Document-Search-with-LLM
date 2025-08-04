
# 📄 Document Search with LLM

A document search system combining **BM25** for lexical search and **semantic embeddings** for reranking, powered by **FAISS** and integrated with **LLMs** for summarization.

---

## 🚀 Features

- **Data Preparation** – Clean and chunk your dataset with metadata.
- **Search** – Two-stage retrieval: BM25 + semantic rerank with Sentence Transformers.
- **Summarization** – Map-reduce LLM summarization for concise answers.
- **API & UI** – FastAPI backend and optional Streamlit frontend.

---

## 📦 Installation

1. **Clone the repository**
   ```bash
   git clone <your_repo_url>
   cd document-search-llm
````

2. **Create a virtual environment**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 🔑 API Key Setup

Create a `.env` file in the project root with your [OpenAI API key](https://platform.openai.com/account/api-keys):

```env
OPENAI_API_KEY=sk-xxxxxx
```

---

## 📂 Data Preparation

Place your `.csv`, `.json`, or `.txt` files in the `data/` folder.

Run the data preparation script:

```bash
python src/data_prep.py
```

---

## 📇 Build Search Index

```bash
python src/search.py
```

---

## 🌐 Run the Backend (FastAPI)

```bash
cd src/app
uvicorn main:app --reload
```

---

## 🖥️ Optional: Run Streamlit Interface

```bash
cd src/app
streamlit run streamlit_app.py
```

---

## 📁 Project Structure

```
document-search-llm/
├── src/
│   ├── data_prep.py         # Clean & chunk data
│   ├── search.py            # Dual-stage retrieval (BM25 + embeddings)
│   ├── summarize.py         # LLM summarization
│   ├── app/
│       ├── main.py          # FastAPI backend
│       └── streamlit_app.py # Streamlit frontend (optional)
├── data/                    # Place your dataset here
├── models/                  # Trained models & indexes
├── requirements.txt
├── README.md
└── .env
```

---

## ⚙️ How It Works

1. **Prep & Clean Data** – Remove noise, split into chunks, store with metadata.
2. **Search** – BM25/Elasticsearch narrows results → semantic rerank with FAISS.
3. **Summarize** – Retrieved docs are summarized via LLM map-reduce.
4. **Serve** – Query via FastAPI API or Streamlit UI.

---

## 📌 API Endpoints

### `/search`

**POST** – Search documents
Request body:

```json
{
  "query": "latest machine learning techniques",
  "top_n": 5
}
```

### `/summarize`

**POST** – Search and summarize
Request body:

```json
{
  "query": "latest machine learning techniques",
  "top_n": 5,
  "max_length": 200
}
```

---

## 💡 Tips for Your Data

* Place your files in `data/`
* Modify `src/data_prep.py` for custom formats
* Use smaller datasets for faster summarization

---

## 🐞 Troubleshooting

* **API Key Error** – Check `.env` file.
* **Elasticsearch not running** – BM25 will fallback automatically.
* **Summarizer Slow** – Reduce `top_n` or summary length.
* **Python Version** – Ensure Python **3.8+**.

---

