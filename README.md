# 📄 AI Research Paper Assistant

[![Python](https://shields.io)](https://python.org)
[![Streamlit](https://shields.io)](https://streamlit.io)
[![FAISS](https://shields.io)](https://github.com)
[![Sentence-Transformers](https://shields.io)](https://sbert.net)

An intelligent NLP-powered research assistant built with **Python** and **Streamlit** to help students and researchers discover, summarize, and analyze academic papers using semantic search.

> *Developed as a BCA Final Major Project.*

---

## 🎯 Problem Statement
Reading academic papers manually is time-consuming due to dense jargon, lengthy formats, and the limitations of traditional keyword searches. **AI Research Paper Assistant** solves this by enabling semantic retrieval, automated summarization, and interactive Q&A over research papers.

---

## ✨ Key Features
* **🔍 Live Paper Search (arXiv API):** Search and fetch metadata (title, authors, abstract, PDF links) for academic papers by topic.
* **📑 PDF Text Extraction & Chunking:** Upload local research PDFs and automatically clean, preprocess, and split text into semantic chunks.
* **🧠 Semantic Search with Vector Embeddings:** Uses `all-MiniLM-L6-v2` (384-dimensional embeddings) and **FAISS** to retrieve contextually relevant sections based on meaning rather than exact keywords.
* **📝 Automated Summarization & Breakdown:** Generates concise summaries and highlights key objectives, methodologies, results, and research gaps.
* **💬 Interactive Document Q&A:** Ask natural-language questions about uploaded papers and receive context-grounded answers.

---

## 🏗️ System Architecture

```text
         USER
           │
           ▼
     STREAMLIT UI (app1.py)
           │
     ┌─────┴─────┐
     ▼           ▼
 arXiv API    PDF Upload
     │           │
     ▼           ▼
Paper Info   PDF Extraction (PyMuPDF / pdfplumber)
     │           │
     │           ▼
     │      Text Preprocessing & Chunking
     │           │
     │           ▼
     │    Sentence Transformers (all-MiniLM-L6-v2)
     │           │
     │           ▼
     │      FAISS Vector Store
     │           │
     │           ▼
     │    Semantic Retrieval & NLP Analysis
     │           │
     └─────┬─────┘
           ▼
   Summary / Q&A / Insights
```

---

## 🛠️ Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Language** | Python |
| **Frontend / UI** | Streamlit |
| **Embeddings & NLP** | Sentence Transformers (`all-MiniLM-L6-v2`), Scikit-learn |
| **Vector Search** | FAISS |
| **PDF Processing** | PyMuPDF / pdfplumber |
| **Data & Storage** | Pandas, NumPy, SQLite |
| **External API** | arXiv API |

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com
cd AI-Research-Paper-Assistant
```

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
streamlit run app1.py
```

---

## 📸 Screenshots
*(Tip: Add 1–2 screenshots or a short GIF of your Streamlit UI here to make the repository stand out!)*

---

## 🔮 Future Improvements
* Multi-paper comparative analysis and citation graph visualization.
* Exportable structured literature review reports (PDF/Markdown).
* Support for additional academic databases (Semantic Scholar, PubMed).

---

## 👤 Author
**Nikhil** ([@hellnikhil](https://github.com))
