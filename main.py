from pdf_extraction import extract_text_from_pdf
from chunking import chunk_text_with_overlap
from embedding import generate_embeddings
from vector_store import create_faiss_index
from summarizer import summarize_text
import faiss
import numpy as np


def main():

    pdf_path = r"c:\Users\nikhil\Downloads\sample1.pdf"

    print("Extracting text...")
    text = extract_text_from_pdf(pdf_path)

    print("Chunking...")
    chunks = chunk_text_with_overlap(text)

    print("Generating embeddings...")
    embeddings = generate_embeddings(chunks)

    print("Creating FAISS index...")
    index = create_faiss_index(embeddings)

    print("\nSystem Ready. Ask your question.")

    while True:
        query = input("\nEnter question (or type exit): ")
        if query.lower() == "exit":
            break

        # Generate embedding for query
        query_embedding = generate_embeddings([query])
        query_embedding = np.array(query_embedding).astype("float32")
        faiss.normalize_L2(query_embedding)

        # Search FAISS
        distances, indices = index.search(query_embedding, k=3)

        # 🔥 Retrieve actual text chunks
        retrieved_chunks = [chunks[i] for i in indices[0]]

        # Combine retrieved chunks
        combined_text = " ".join(retrieved_chunks)

        print("\nGenerating answer...\n")

        # Summarize combined text
        answer = summarize_text(combined_text)

        print("Answer:")
        print(answer)


if __name__ == "__main__":
    main()
