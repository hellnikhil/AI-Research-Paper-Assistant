import streamlit as st
import tempfile
import numpy as np
import faiss
import time

from pdf_extraction import extract_text_from_pdf
from chunking import chunk_text_with_overlap
from embedding import generate_embeddings
from vector_store import create_faiss_index
from summarizer import summarize_text

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🚀",
    layout="wide"
)

# ─────────────────────────────────────────────
# GLOBAL CSS (PRO UI)
# ─────────────────────────────────────────────
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #020617, #0f172a);
    color: white;
}

/* HERO */
.hero {
    padding: 40px;
    border-radius: 18px;
    background: linear-gradient(135deg, #4f46e5, #9333ea);
    text-align: center;
    margin-bottom: 30px;
}
.hero h1 {
    font-size: 3rem;
    margin-bottom: 10px;
}
.hero p {
    color: #e0e7ff;
    font-size: 1.2rem;
}

/* Cards */
.card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 14px;
    border: 1px solid rgba(255,255,255,0.1);
}

/* Chat bubble */
.chat {
    background: #1f2937;
    padding: 15px;
    border-radius: 12px;
    margin-top: 10px;
    border-left: 4px solid #6366f1;
}

/* Footer */
.footer {
    text-align:center;
    color:gray;
    margin-top:40px;
}

</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
st.sidebar.title("🚀 AI Assistant")

page = st.sidebar.radio(
    "Navigation",
    ["🏠 Home", "📄 My Papers"]
)

st.sidebar.markdown("---")
st.sidebar.caption("Powered by NLP + FAISS + Transformers")

# ─────────────────────────────────────────────
# BACKEND FUNCTIONS
# ─────────────────────────────────────────────
def build_index(pdf_path):
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text_with_overlap(text)
    embeddings = generate_embeddings(chunks)
    index = create_faiss_index(embeddings)
    return chunks, index

def answer_query(query, chunks, index):
    query_emb = generate_embeddings([query])
    query_emb = np.array(query_emb).astype("float32")
    faiss.normalize_L2(query_emb)

    distances, indices = index.search(query_emb, k=5)
    retrieved = [chunks[i] for i in indices[0]]

    combined = " ".join(retrieved)
    return summarize_text(combined)

# ─────────────────────────────────────────────
# HOME PAGE
# ─────────────────────────────────────────────
if page == "🏠 Home":

    st.markdown("""
    <div class="hero">
        <h1>🚀 AI Research Assistant</h1>
        <p>Analyze papers • Ask questions • Get instant AI insights</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("📄 Papers Supported", "PDF")
    col2.metric("⚡ Response Speed", "Fast")
    col3.metric("🤖 Models", "MiniLM + Pegasus")

    st.markdown("---")

    st.markdown("### 🔥 Features")

    f1, f2, f3 = st.columns(3)

    f1.markdown("📄 Upload Research Papers")
    f2.markdown("🤖 Ask AI Questions")
    f3.markdown("⚡ Instant Summaries")

# ─────────────────────────────────────────────
# MY PAPERS PAGE
# ─────────────────────────────────────────────
elif page == "📄 My Papers":

    st.markdown("## 📄 Upload & Analyze Paper")

    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded_file:

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            pdf_path = tmp.name

        st.success("✅ File uploaded successfully")

        # Loading animation
        st.markdown("### ⏳ Processing document...")
        progress = st.progress(0)

        for i in range(100):
            time.sleep(0.01)
            progress.progress(i + 1)

        chunks, index = build_index(pdf_path)

        st.success(f"Indexed {len(chunks)} chunks")

        # Preview
        st.subheader("📑 Preview")
        st.write(chunks[:2])

        # Query input
        query = st.text_input("💬 Ask something about the paper")

        if query:
            with st.spinner("Thinking..."):
                answer = answer_query(query, chunks, index)

            st.markdown(f"""
            <div class="chat">
                🤖 <b>AI Answer</b><br><br>
                {answer}
            </div>
            """, unsafe_allow_html=True)

            # Download button
            st.download_button(
                "⬇️ Download Answer",
                answer,
                file_name="answer.txt"
            )

    else:
        st.info("Upload a PDF to start")

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div class="footer">
Made with ❤️ | Final Year Major Project
</div>
""", unsafe_allow_html=True)