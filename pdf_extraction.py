import fitz  # PyMuPDF
import re

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""

    for i, page in enumerate(doc):
        if i > 2:   # Only first 3 pages
            break
        text += page.get_text()

    # Clean broken formatting
    text = re.sub(r'-\n', '', text)       # Remove broken hyphen words
    text = re.sub(r'\n', ' ', text)       # Replace newlines with space
    text = re.sub(r'\s+', ' ', text)      # Remove extra spaces
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)

    return text
