# import os
import os
from typing import List
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import docx
from services.vector_store import VectorStore


class DocumentService:
    def __init__(self, embedding_model_path: str = "all-MiniLM-L6-v2"):
        self.embedding_model = SentenceTransformer(embedding_model_path)
        self.vector_store = VectorStore(
            embedding_dim=self.embedding_model.get_sentence_embedding_dimension()
        )

    def load_pdf(self, file_path: str) -> str:
        """Extract text from a PDF file. Try pypdf first, then fall back to PyMuPDF if available."""
        text = ""
        # Primary: pypdf
        try:
            reader = PdfReader(file_path)
            for page in reader.pages:
                text += page.extract_text() or ""
        except Exception as e:
            print(f"Error loading PDF with pypdf: {e}")

        # Fallback: PyMuPDF (fitz)
        if not text.strip():
            try:
                import fitz  # PyMuPDF
                with fitz.open(file_path) as doc:
                    for page in doc:
                        text += page.get_text("text") or ""
                if not text.strip():
                    print("PyMuPDF extracted no text; the PDF may be scanned images. Consider OCR.")
            except Exception as e:
                print(f"PyMuPDF fallback failed or not installed: {e}")

        if not text.strip():
            print(f"⚠️ No text extracted from PDF: {file_path}")
        return text

    def load_docx(self, file_path: str) -> str:
        """Extract text from a DOCX file."""
        try:
            doc = docx.Document(file_path)
            return "\n".join([para.text for para in doc.paragraphs])
        except Exception as e:
            print(f"Error loading DOCX: {e}")
            return ""

    def load_txt(self, file_path: str) -> str:
        """Read plain text file."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            print(f"Error loading TXT: {e}")
            return ""

    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Split text into overlapping word-based chunks."""
        words = text.split()
        chunks: List[str] = []
        step = max(1, chunk_size - overlap)
        for i in range(0, len(words), step):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def embed_and_store(self, texts: List[str], source: str):
        """Generate embeddings for chunks and add them with metadata to the vector store."""
        embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)
        docs = [
            {"text": txt, "embedding": emb.tolist(), "metadata": {"source": source}}
            for txt, emb in zip(texts, embeddings)
        ]
        self.vector_store.add_embeddings(docs)

    def process_document(self, file_path: str):
        """Load, chunk, embed, and store a document by file type."""
        ext = os.path.splitext(file_path)[-1].lower()
        if ext == ".pdf":
            text = self.load_pdf(file_path)
        elif ext == ".docx":
            text = self.load_docx(file_path)
        elif ext == ".txt":
            text = self.load_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        if not text.strip():
            print(f"⚠️ No text extracted from {file_path}; skipping embedding.")
            return

        chunks = self.chunk_text(text)
        if not chunks:
            print(f"⚠️ No chunks produced for {file_path}; skipping embedding.")
            return

        self.embed_and_store(chunks, source=file_path)
        print(f"✅ Processed and stored document: {file_path} ({len(chunks)} chunks)")


# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    service = DocumentService(embedding_model_path="all-MiniLM-L6-v2")  # ✅ use a sentence-transformer
    # Replace with your actual file path
    file_path = "data/sample.pdf"
    if os.path.exists(file_path):
        service.process_document(file_path)
    else:
        print(f"File not found: {file_path}")