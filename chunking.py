def chunk_text_with_overlap(text, chunk_size=400, overlap=100):
    
    # Remove references section first
    if "References" in text:
        text = text.split("References")[0]

    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = words[start:end]
        chunks.append(" ".join(chunk))
        start += chunk_size - overlap

    return chunks
