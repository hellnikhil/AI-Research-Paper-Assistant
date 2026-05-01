import sqlite3

def save_chunks_to_db(paper_id, chunks):

    conn = sqlite3.connect("research_papers.db")
    cursor = conn.cursor()

    for idx, chunk in enumerate(chunks):
        cursor.execute("""
            INSERT INTO chunks (paper_id, chunk_text, faiss_id)
            VALUES (?, ?, ?)
        """, (paper_id, chunk, None))

    conn.commit()
    conn.close()
