import streamlit as st
import tempfile
import numpy as np
import html
import faiss
import urllib.request
import urllib.error
import urllib.parse
import xml.etree.ElementTree as ET
import time

from pdf_extraction import extract_text_from_pdf
from chunking import chunk_text_with_overlap
from embedding import generate_embeddings
from vector_store import create_faiss_index
from summarizer import summarize_text

st.set_page_config(
    page_title="AI Research Paper Assistant",
    page_icon="paper",
    layout="wide",
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #020617, #0f172a);
    color: white;
}
.main-title {
    text-align: center;
    font-size: 2.8rem;
    font-weight: 800;
    margin-bottom: 5px;
    background: linear-gradient(135deg, #6366f1, #a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.sub-text {
    text-align: center;
    color: #9ca3af;
    margin-bottom: 20px;
}
.answer-box {
    background: #111827;
    border-radius: 10px;
    padding: 15px;
    border-left: 4px solid #6366f1;
    margin-top: 10px;
    color: white;
}
.stButton>button {
    background: linear-gradient(135deg, #6366f1, #9333ea);
    color: white;
    border-radius: 8px;
    border: none;
}
.paper-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.paper-title {
    font-size: 1rem;
    font-weight: 600;
    color: #e2e8f0;
    margin-bottom: 6px;
}
.paper-meta {
    font-size: 0.8rem;
    color: #9ca3af;
}
.tag {
    background: #1e3a5f;
    color: #93c5fd;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 0.72rem;
    margin-right: 4px;
    display: inline-block;
}
.trend-badge {
    display: inline-block;
    background: linear-gradient(135deg, #f59e0b, #ef4444);
    color: white;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 10px;
    margin-left: 8px;
}
.industry-label {
    font-size: 0.75rem;
    color: #a78bfa;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.section-head {
    font-size: 1.35rem;
    font-weight: 700;
    margin-bottom: 1rem;
    color: #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">AI Research Paper Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Upload papers - Search arXiv - Ask smart AI questions</div>', unsafe_allow_html=True)

if "show_intro" not in st.session_state:
    st.session_state.show_intro = True

if st.session_state.show_intro:
    st.markdown("""
    <div style="background:#111827;border-radius:12px;padding:20px;border:1px solid #374151;margin-bottom:20px;">
    """, unsafe_allow_html=True)

    st.markdown("## Welcome to AI Research Paper Assistant")

    st.markdown("""
**What is a Research Paper?**  
A research paper presents original ideas, experiments, or analysis on a topic.

**Types of Papers:**
- **Research Paper** - New findings
- **Review Paper** - Summary of existing work

**What this app does:**
- Browse trending papers by industry
- Upload and analyze PDFs
- Search papers from arXiv
- Ask questions like ChatGPT
- Get summaries and conclusions

**Tip:** Start by checking trending papers on the Home tab.
    """)

    if st.button("Start Exploring"):
        st.session_state.show_intro = False

    st.markdown("</div>", unsafe_allow_html=True)

with st.sidebar:
    st.title("Settings")
    k_value = st.slider("Search Depth", 2, 10, 3)


def build_index_from_path(pdf_path: str):
    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text_with_overlap(text)
    embeddings = generate_embeddings(chunks)
    index = create_faiss_index(embeddings)
    return chunks, index


def answer_query(query: str, chunks: list, index) -> str:
    query_emb = generate_embeddings([query])
    query_emb = np.array(query_emb).astype("float32")
    faiss.normalize_L2(query_emb)

    distances, indices = index.search(query_emb, k=5)
    retrieved = [chunks[i] for i in indices[0] if 0 <= i < len(chunks)]
    combined = " ".join(retrieved)

    return summarize_text(combined)


def _arxiv_request(url: str, retries: int = 4, base_delay: float = 3.0) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "ResearchAssistant/1.0"}
            )
            with urllib.request.urlopen(req, timeout=30) as response:
                return response.read()

        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503):
                time.sleep(base_delay * (2 ** attempt))
            else:
                raise

        except urllib.error.URLError:
            time.sleep(base_delay * (2 ** attempt))

    raise RuntimeError("arXiv API failed after retries. Please wait a minute and try again.")


def search_arxiv(query: str, max_results: int = 8) -> list:
    base = "http://export.arxiv.org/api/query?"
    params = urllib.parse.urlencode({
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    })

    time.sleep(1)
    xml_data = _arxiv_request(base + params)
    return _parse_arxiv_xml(xml_data)


def fetch_trending_by_category(arxiv_cat: str, max_results: int = 10) -> list:
    base = "http://export.arxiv.org/api/query?"
    params = urllib.parse.urlencode({
        "search_query": f"cat:{arxiv_cat}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })

    time.sleep(1)
    xml_data = _arxiv_request(base + params)
    return _parse_arxiv_xml(xml_data)


def _parse_arxiv_xml(xml_data: bytes) -> list:
    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    root = ET.fromstring(xml_data)
    papers = []

    for entry in root.findall("atom:entry", ns):
        raw_id = entry.find("atom:id", ns).text or ""
        arxiv_id = raw_id.split("/abs/")[-1].split("v")[0]

        title = (entry.find("atom:title", ns).text or "").replace("\n", " ").strip()
        summary = (entry.find("atom:summary", ns).text or "").replace("\n", " ").strip()
        authors = [
            a.find("atom:name", ns).text or "Unknown"
            for a in entry.findall("atom:author", ns)
        ]
        published = (entry.find("atom:published", ns).text or "")[:10]
        cats = [c.get("term", "") for c in entry.findall("atom:category", ns)]

        papers.append({
            "id": arxiv_id,
            "title": title,
            "summary": summary,
            "authors": authors,
            "published": published,
            "categories": cats[:3],
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
            "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
        })

    return papers


def download_arxiv_to_tmp(arxiv_id: str) -> str:
    data = _arxiv_request(f"https://arxiv.org/pdf/{arxiv_id}")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    tmp.write(data)
    tmp.close()
    return tmp.name


def render_paper_card(paper: dict, rank: int | None = None) -> None:
    safe_title = html.escape(paper["title"])
    safe_published = html.escape(paper["published"])

    is_review = any(
        word in paper["title"].lower()
        for word in ["review", "survey", "overview"]
    )

    cats_html = " ".join(
        f'<span class="tag">{html.escape(category)}</span>'
        for category in paper["categories"]
    )

    authors_str = ", ".join(
        html.escape(author)
        for author in paper["authors"][:3]
    )

    if len(paper["authors"]) > 3:
        authors_str += f" +{len(paper['authors']) - 3} more"

    rank_colors = {
        1: "#f59e0b",
        2: "#94a3b8",
        3: "#b45309",
    }

    rank_html = ""
    card_style = ""
    trending_badge = ""

    if rank is not None:
        rank_color = rank_colors.get(rank, "#6366f1")
        rank_html = (
            f'<span style="color:{rank_color}; font-size:0.85rem; '
            f'margin-right:8px;">#{rank}</span>'
        )
        card_style = f' style="border-left: 4px solid {rank_color};"'

        if rank <= 3:
            trending_badge = "<span class='trend-badge'>TRENDING</span>"

    review_badge = "<span class='tag'>Review</span>" if is_review else ""

    st.markdown(
        f"""<div class="paper-card"{card_style}>
    <div class="paper-title">
        {rank_html}{safe_title}
        {trending_badge}
        {review_badge}
    </div>
    <div class="paper-meta">
        Authors: {authors_str} &nbsp;|&nbsp; Date: {safe_published} &nbsp;|&nbsp; {cats_html}
    </div>
</div>""",
        unsafe_allow_html=True,
    )


INDUSTRIES = {
    "Artificial Intelligence": "cs.AI",
    "Machine Learning": "cs.LG",
    "Computer Vision": "cs.CV",
    "Natural Language Processing": "cs.CL",
    "Cybersecurity": "cs.CR",
    "Bioinformatics & Health": "q-bio.QM",
    "Robotics": "cs.RO",
    "Networking & Systems": "cs.NI",
    "Data Science & Statistics": "stat.ML",
    "Climate & Environment": "physics.ao-ph",
    "Medical AI": "eess.IV",
    "Space & Astrophysics": "astro-ph.GA",
    "Finance & Economics": "q-fin.ST",
    "Quantum Computing": "quant-ph",
}


tab0, tab1, tab2 = st.tabs(["Home", "My Papers", "arXiv Search"])


with tab0:
    st.markdown("### Trending Research Papers by Industry")
    st.markdown(
        "<p style='color:#9ca3af; font-size:0.9rem;'>"
        "Showing the most recently submitted papers from arXiv, sorted by date and filtered by industry."
        "</p>",
        unsafe_allow_html=True,
    )

    industry_names = list(INDUSTRIES.keys())
    cols_top = st.columns([3, 1, 1])

    with cols_top[0]:
        selected_industry = st.selectbox(
            "Choose an Industry",
            industry_names,
            index=0,
            key="home_industry",
        )

    with cols_top[1]:
        num_trending = st.selectbox(
            "# Papers",
            [5, 8, 10, 15],
            index=1,
            key="home_n",
        )

    with cols_top[2]:
        st.markdown("<br>", unsafe_allow_html=True)
        refresh_btn = st.button("Refresh", key="home_refresh")

    arxiv_cat = INDUSTRIES[selected_industry]
    cache_key = f"trending_{arxiv_cat}_{num_trending}"

    if cache_key not in st.session_state or refresh_btn:
        with st.spinner(f"Fetching latest papers in {selected_industry} ..."):
            try:
                st.session_state[cache_key] = fetch_trending_by_category(
                    arxiv_cat,
                    max_results=num_trending,
                )
            except Exception as exc:
                st.error(f"Could not fetch papers: {exc}")
                st.session_state[cache_key] = []

    trending_papers = st.session_state.get(cache_key, [])

    if trending_papers:
        st.markdown(
            f"<p class='industry-label'>"
            f"{html.escape(selected_industry)} - "
            f"arXiv category: <code style='color:#7dd3fc'>{html.escape(arxiv_cat)}</code> - "
            f"{len(trending_papers)} latest papers"
            f"</p>",
            unsafe_allow_html=True,
        )

        st.divider()

        for rank, paper in enumerate(trending_papers, start=1):
            render_paper_card(paper, rank=rank)

            with st.expander("Abstract"):
                st.write(paper["summary"])

            btn_a, btn_b = st.columns(2)

            with btn_a:
                st.link_button("View on arXiv", paper["abs_url"])

            with btn_b:
                st.link_button("PDF", paper["pdf_url"])

            st.divider()

    else:
        st.info("No trending papers loaded yet.")


with tab1:
    st.markdown(
        '<div class="section-head">Upload a Research Paper (PDF)</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "",
        type=["pdf"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            pdf_path = tmp.name

        with st.spinner("Processing document..."):
            chunks, index = build_index_from_path(pdf_path)

        st.success(f"{uploaded_file.name} processed - {len(chunks)} chunks indexed")

        query = st.text_input("Ask a question about the paper")

        if query:
            with st.spinner("Generating answer..."):
                answer = answer_query(query, chunks, index)

            st.subheader("Answer:")
            st.markdown(
                f'<div class="answer-box">{html.escape(answer)}</div>',
                unsafe_allow_html=True,
            )

    else:
        st.info("Upload a PDF to start asking questions.")


with tab2:
    st.markdown(
        '<div class="section-head">Search arXiv Papers</div>',
        unsafe_allow_html=True,
    )

    col_q, col_n = st.columns([5, 1])

    with col_q:
        query_arxiv = st.text_input(
            "Search keyword, topic, or author:",
            placeholder="e.g. transformer attention, RLHF, medical imaging...",
            key="arxiv_query",
        )

    with col_n:
        n_results = st.selectbox("Results", [5, 8, 10, 15], index=1)

    paper_type = st.selectbox(
        "Select Paper Type",
        ["All", "Review Papers", "Research Papers"],
    )

    if st.button("Search arXiv"):
        if not query_arxiv.strip():
            st.warning("Please enter a search term.")

        else:
            with st.spinner(f"Searching arXiv for '{query_arxiv}'..."):
                try:
                    papers = search_arxiv(query_arxiv, max_results=n_results)
                except Exception as exc:
                    st.error(f"Search failed: {exc}")
                    papers = []

            if papers:
                st.markdown(
                    f"**{len(papers)} papers found** for *{html.escape(query_arxiv)}*"
                )
                st.divider()

                shown = 0

                for paper in papers:
                    is_review = any(
                        word in paper["title"].lower()
                        for word in ["review", "survey", "overview"]
                    )

                    if "Review" in paper_type and not is_review:
                        continue

                    if "Research" in paper_type and is_review:
                        continue

                    shown += 1

                    render_paper_card(paper)

                    with st.expander("Abstract"):
                        st.write(paper["summary"])

                    btn1, btn2 = st.columns([1, 1])

                    with btn1:
                        st.link_button("View on arXiv", paper["abs_url"])

                    with btn2:
                        st.link_button("PDF", paper["pdf_url"])

                    st.divider()

                if shown == 0:
                    st.warning("No papers matched that filter.")

            else:
                st.warning("No results found. Try a different keyword.")
