import streamlit as st
import tempfile
import numpy as np
import faiss
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import os

from pdf_extraction import extract_text_from_pdf
from chunking import chunk_text_with_overlap
from embedding import generate_embeddings
from vector_store import create_faiss_index
from summarizer import summarize_text

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Research Paper Assistant",
    page_icon="📄",
    layout="wide",
)

import time
import streamlit as st

# ─────────────────────────────────────────────
# 🎨 FULL UI UPGRADE (REPLACE OLD CSS + TITLE)
# ─────────────────────────────────────────────

st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #020617, #0f172a);
    color: white;
}

/* Main Title */
.main-title {
    text-align: center;
    font-size: 2.8rem;
    font-weight: 800;
    margin-bottom: 5px;
    background: linear-gradient(135deg, #6366f1, #a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Subtitle */
.sub-text {
    text-align: center;
    color: #9ca3af;
    margin-bottom: 20px;
}

/* Glass Card */
.glass-card {
    background: rgba(255,255,255,0.05);
    backdrop-filter: blur(10px);
    border-radius: 12px;
    padding: 1rem;
    border: 1px solid rgba(255,255,255,0.1);
    margin-bottom: 1rem;
}

/* Answer Box */
.answer-box {
    background: #111827;
    border-radius: 10px;
    padding: 15px;
    border-left: 4px solid #6366f1;
    margin-top: 10px;
    color: white;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg, #6366f1, #9333ea);
    color: white;
    border-radius: 8px;
    border: none;
}

/* Input */
.stTextInput input {
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# ── Header ─────────────────────────────────────────────
st.markdown('<div class="main-title">📄 AI Research Paper Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Upload papers • Search arXiv • Ask smart AI questions</div>', unsafe_allow_html=True)

# ── Intro Popup State ─────────────────────────
if "show_intro" not in st.session_state:
    st.session_state.show_intro = True
if st.session_state.show_intro:
    st.markdown("""
    <div style="
        background: #111827;
        border-radius: 12px;
        padding: 20px;
        border: 1px solid #374151;
        margin-bottom: 20px;
    ">
    """, unsafe_allow_html=True)

    st.markdown("## 👋 Welcome to AI Research Paper Assistant")

    st.markdown("""
**📄 What is a Research Paper?**  
A research paper presents original ideas, experiments, or analysis on a topic.

**📋 Types of Papers:**
- **Research Paper** → New findings  
- **Review Paper** → Summary of existing work  

**🤖 What this app does:**
- Upload & analyze PDFs  
- Search papers from arXiv  
- Ask questions like ChatGPT  
- Get summaries & conclusions  

💡 **Tip:** Start by uploading a paper or searching a topic.
    """)

    if st.button("🚀 Start Exploring"):
        st.session_state.show_intro = False

    st.markdown("</div>", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    k_value = st.slider("Search Depth", 2, 10, 3)


# ── Chat-style Answer Function ─────────────────────────
def show_answer(answer):
    placeholder = st.empty()
    text = ""

    for word in answer.split():
        text += word + " "
        placeholder.markdown(
            f'<div class="answer-box">🤖 {text}</div>',
            unsafe_allow_html=True
        )
        time.sleep(0.01)
# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def build_index_from_path(pdf_path: str):
    """Run the full pipeline on a local PDF and return (chunks, faiss_index)."""
    text      = extract_text_from_pdf(pdf_path)
    chunks    = chunk_text_with_overlap(text)
    embeddings = generate_embeddings(chunks)
    index     = create_faiss_index(embeddings)
    return chunks, index


def answer_query(query: str, chunks: list, index) -> str:
    """Embed query, retrieve top chunks, summarize."""
    query_emb = generate_embeddings([query])
    query_emb = np.array(query_emb).astype("float32")
    faiss.normalize_L2(query_emb)

    distances, indices = index.search(query_emb, k=5)
    retrieved = [chunks[i] for i in indices[0]]
    combined  = " ".join(retrieved)
    return summarize_text(combined)


# ── arXiv helpers ──────────────────────────────────────────────────────────────

def search_arxiv(query: str, max_results: int = 8) -> list[dict]:
    base = "http://export.arxiv.org/api/query?"
    params = urllib.parse.urlencode({
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    })
    with urllib.request.urlopen(base + params, timeout=20) as r:
        xml_data = r.read()

    ns = {
        "atom":   "http://www.w3.org/2005/Atom",
        "arxiv":  "http://arxiv.org/schemas/atom",
    }
    root   = ET.fromstring(xml_data)
    papers = []
    for entry in root.findall("atom:entry", ns):
        raw_id   = entry.find("atom:id", ns).text or ""
        arxiv_id = raw_id.split("/abs/")[-1].split("v")[0]
        title    = (entry.find("atom:title",   ns).text or "").replace("\n", " ").strip()
        summary  = (entry.find("atom:summary", ns).text or "").replace("\n", " ").strip()
        authors  = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)]
        published = (entry.find("atom:published", ns).text or "")[:10]
        cats     = [c.get("term", "") for c in entry.findall("atom:category", ns)]
        papers.append({
            "id":        arxiv_id,
            "title":     title,
            "summary":   summary,
            "authors":   authors,
            "published": published,
            "categories": cats[:3],
            "pdf_url":   f"https://arxiv.org/pdf/{arxiv_id}",
            "abs_url":   f"https://arxiv.org/abs/{arxiv_id}",
        })
    return papers


def download_arxiv_to_tmp(arxiv_id: str) -> str:
    """Download arXiv PDF → temp file, return path."""
    url = f"https://arxiv.org/pdf/{arxiv_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "ResearchAssistant/1.0"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        data = resp.read()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp.write(data)
    tmp.close()
    return tmp.name


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════

tab1, tab2 = st.tabs(["📄 My Papers", "🌐 arXiv Search"])


# ══ TAB 1: Upload & Q&A (your original feature) ════════════════════════════════
with tab1:
    st.markdown('<div class="section-head">Upload a Research Paper (PDF)</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("", type=["pdf"], label_visibility="collapsed")

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            pdf_path = tmp.name

        with st.spinner("Processing document..."):
            chunks, index = build_index_from_path(pdf_path)

        st.success(f"✅ **{uploaded_file.name}** processed — {len(chunks)} chunks indexed")

        query = st.text_input("Ask a question about the paper")

        if query:
            with st.spinner("Generating answer..."):
                answer = answer_query(query, chunks, index)
            st.subheader("Answer:")
            st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)
    else:
        st.info("👆 Upload a PDF to start asking questions.")



# ══ TAB 2: arXiv Search ════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-head">Search arXiv Papers</div>', unsafe_allow_html=True)

    col_q, col_n = st.columns([5, 1])
    with col_q:
        query_arxiv = st.text_input(
            "Search keyword, topic, or author:",
            placeholder="e.g. transformer attention, RLHF, medical imaging...",
            key="arxiv_query",
        )
    with col_n:
        n_results = st.selectbox("Results", [5, 8, 10, 15], index=1)

    # 🔥 NEW: Paper Type Filter
    paper_type = st.selectbox(
        "📂 Select Paper Type",
        ["🔁 All", "📋 Review Papers", "📄 Research Papers"]
    )

    if st.button("🔍 Search arXiv"):
        if not query_arxiv.strip():
            st.warning("Please enter a search term.")
        else:
            with st.spinner(f"Searching arXiv for '{query_arxiv}'..."):
                try:
                    papers = search_arxiv(query_arxiv, max_results=n_results)
                except Exception as e:
                    st.error(f"Search failed: {e}")
                    papers = []

            if papers:
                st.markdown(f"**{len(papers)} papers found** for *{query_arxiv}*")
                st.divider()

                for i, paper in enumerate(papers):

                    # 🔥 NEW: Detect review papers
                    is_review = any(word in paper["title"].lower() for word in ["review", "survey", "overview"])

                    # 🔥 NEW: Apply filter
                    if "Review" in paper_type and not is_review:
                        continue
                    if "Research" in paper_type and is_review:
                        continue

                    cats_html = " ".join(
                        f'<span class="tag">{c}</span>' for c in paper["categories"]
                    )

                    authors_str = ", ".join(paper["authors"][:3])
                    if len(paper["authors"]) > 3:
                        authors_str += f" +{len(paper['authors'])-3} more"

                    # 🔥 UPDATED UI with badge
                    st.markdown(f"""
                    <div class="paper-card">
                        <div class="paper-title">
                            {paper['title']}
                            {"<span class='tag'>📋 Review</span>" if is_review else ""}
                        </div>
                        <div class="paper-meta">
                            👤 {authors_str} &nbsp;|&nbsp; 📅 {paper['published']} &nbsp;|&nbsp; {cats_html}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    with st.expander("📝 Abstract"):
                        st.write(paper["summary"])

                    btn1, btn2 = st.columns([1, 1])
                    with btn1:
                        st.link_button("🔗 View on arXiv", paper["abs_url"])
                    with btn2:
                        st.link_button("⬇️ PDF", paper["pdf_url"])

                    st.divider()
            else:
                st.warning("No results found. Try a different keyword.")