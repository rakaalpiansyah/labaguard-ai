import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.knowledge_base import DocumentChunk, UMKMRetriever, load_knowledge_base

DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"


@dataclass
class RagChunk:
    chunk_id: str
    source_file: str
    section_title: str
    content: str
    score: float = 0.0
    backend: str = "tfidf"


def extract_pdf_text(pdf_path: str | Path) -> str:
    """Extract readable plain text from all pages of a PDF using PyMuPDF."""
    path = Path(pdf_path)
    try:
        with pymupdf.open(str(path)) as doc:
            pages_text = [page.get_text("text") for page in doc]
    except Exception as exc:
        raise ValueError(f"Gagal membaca file PDF: {exc}") from exc

    combined = "\n".join(pages_text).strip()
    if not combined:
        raise ValueError(
            "PDF kosong atau tidak memiliki teks terbaca (kemungkinan hasil scan gambar)."
        )
    return combined


def _build_pdf_document(pdf_path: str | Path, chunk_id: str) -> Document:
    pdf_text = extract_pdf_text(pdf_path)
    pdf_name = Path(pdf_path).name
    return Document(
        page_content=(
            f"Dokumen: {pdf_name}\n"
            f"Topik: Lampiran PDF Pengguna\n\n"
            f"{pdf_text}"
        ),
        metadata={
            "chunk_id": chunk_id,
            "source_file": pdf_name,
            "section_title": "Lampiran PDF Pengguna",
        },
    )


def load_markdown_and_pdf_documents(
    kb_dir: str | Path,
    extra_pdf_paths: Optional[List[str | Path]] = None,
) -> List[Document]:
    """Load Markdown KB sections and optional user PDFs as LangChain Documents."""
    kb_chunks = load_knowledge_base(kb_dir)
    documents: List[Document] = [
        Document(
            page_content=chunk.content,
            metadata={
                "chunk_id": chunk.chunk_id,
                "source_file": chunk.source_file,
                "section_title": chunk.section_title,
            },
        )
        for chunk in kb_chunks
    ]

    if extra_pdf_paths:
        for idx, pdf_path in enumerate(extra_pdf_paths, start=1):
            documents.append(_build_pdf_document(pdf_path, chunk_id=f"pdf_{idx:03d}"))

    return documents


def split_umkm_documents(
    documents: List[Document],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> List[Document]:
    """Split documents while preserving source_file, section_title, and unique chunk_id."""
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    split_docs = splitter.split_documents(documents)

    seen_counts: Dict[str, int] = {}
    normalized: List[Document] = []
    for idx, doc in enumerate(split_docs, start=1):
        metadata = dict(doc.metadata)
        base_id = str(metadata.get("chunk_id") or f"chunk_{idx:03d}")
        part_num = seen_counts.get(base_id, 0) + 1
        seen_counts[base_id] = part_num

        metadata["chunk_id"] = base_id if part_num == 1 else f"{base_id}_p{part_num}"
        metadata.setdefault("source_file", "unknown")
        metadata.setdefault("section_title", "Umum")

        normalized.append(Document(page_content=doc.page_content, metadata=metadata))

    return normalized


def _compute_kb_checksum(kb_dir: Path) -> str:
    hasher = hashlib.sha256()
    for md_path in sorted(kb_dir.glob("*.md")):
        data = md_path.read_bytes()
        hasher.update(md_path.name.encode("utf-8"))
        hasher.update(str(len(data)).encode("utf-8"))
        hasher.update(data)
    return hasher.hexdigest()


def _docs_to_tfidf_chunks(documents: List[Document]) -> List[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id=str(doc.metadata.get("chunk_id", f"chunk_{idx:03d}")),
            source_file=str(doc.metadata.get("source_file", "unknown")),
            section_title=str(doc.metadata.get("section_title", "Umum")),
            content=doc.page_content,
            score=0.0,
        )
        for idx, doc in enumerate(documents, start=1)
    ]


def _describe_embeddings(embeddings: Any) -> Dict[str, Any]:
    cls = type(embeddings)
    embedding_class = f"{cls.__module__}.{cls.__qualname__}"
    embedding_name = str(
        getattr(embeddings, "model", None)
        or getattr(embeddings, "model_name", None)
        or cls.__name__
    )
    raw_dim = getattr(embeddings, "size", None)
    if raw_dim is None:
        raw_dim = getattr(embeddings, "output_dimensionality", None)
    if raw_dim is None:
        raw_dim = getattr(embeddings, "dimension", None)
    if raw_dim is None:
        raw_dim = getattr(embeddings, "dim", None)
    embedding_dim = int(raw_dim) if raw_dim is not None else None
    return {
        "embedding_class": embedding_class,
        "embedding_name": embedding_name,
        "embedding_dim": embedding_dim,
    }


class HybridRAGRetriever:
    """Hybrid FAISS vector retriever with automatic local TF-IDF fallback."""

    def __init__(
        self,
        kb_dir: str | Path,
        index_dir: str | Path = "data/faiss_umkm_index",
        api_key: Optional[str] = None,
        embedding_model: Optional[Any] = None,
        prefer_faiss: bool = True,
    ) -> None:
        self.kb_dir = Path(kb_dir)
        self.index_dir = Path(index_dir)
        self.prefer_faiss = prefer_faiss
        clean_api_key = api_key.strip() if isinstance(api_key, str) else None

        raw_docs = load_markdown_and_pdf_documents(self.kb_dir)
        self._documents = split_umkm_documents(raw_docs)
        self._tfidf_chunks: List[DocumentChunk] = _docs_to_tfidf_chunks(self._documents)
        self._tfidf_retriever = UMKMRetriever(self._tfidf_chunks)

        self._vectorstore: Optional[FAISS] = None
        self._embeddings: Optional[Any] = None
        self._pdf_counter: int = 0
        self.active_backend: str = "tfidf_fallback"
        self.fallback_reason: Optional[str] = None

        if not prefer_faiss:
            self.fallback_reason = "Mode retriever lokal TF-IDF dipilih secara eksplisit."
            return

        if embedding_model is None and not clean_api_key:
            self.fallback_reason = (
                "GEMINI_API_KEY tidak tersedia; menggunakan retriever TF-IDF lokal."
            )
            return

        try:
            self._embeddings = (
                embedding_model
                if embedding_model is not None
                else GoogleGenerativeAIEmbeddings(
                    model=DEFAULT_EMBEDDING_MODEL,
                    google_api_key=clean_api_key,
                )
            )
            self._vectorstore = self._load_or_build_faiss(self._documents)
            self.active_backend = "faiss"
            self.fallback_reason = None
        except Exception as exc:
            self._vectorstore = None
            self.active_backend = "tfidf_fallback"
            self.fallback_reason = (
                f"Gagal menginisialisasi FAISS ({exc}); beralih ke retriever TF-IDF lokal."
            )

    def _load_or_build_faiss(self, split_docs: List[Document]) -> FAISS:
        checksum = _compute_kb_checksum(self.kb_dir)
        emb_info = _describe_embeddings(self._embeddings)
        manifest_path = self.index_dir / "manifest.json"
        faiss_file = self.index_dir / "index.faiss"
        pkl_file = self.index_dir / "index.pkl"

        if manifest_path.exists() and faiss_file.exists() and pkl_file.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                dim_matches = (
                    emb_info["embedding_dim"] is None
                    or manifest.get("embedding_dim") == emb_info["embedding_dim"]
                )
                if (
                    manifest.get("checksum") == checksum
                    and manifest.get("doc_count") == len(split_docs)
                    and manifest.get("embedding_class") == emb_info["embedding_class"]
                    and manifest.get("embedding_name") == emb_info["embedding_name"]
                    and dim_matches
                ):
                    return FAISS.load_local(
                        str(self.index_dir),
                        self._embeddings,
                        allow_dangerous_deserialization=True,
                    )
            except Exception:
                # Rebuild cache cleanly if manifest or index files are unreadable
                pass

        self.index_dir.mkdir(parents=True, exist_ok=True)
        vectorstore = FAISS.from_documents(split_docs, self._embeddings)
        vectorstore.save_local(str(self.index_dir))
        index_dim = (
            int(vectorstore.index.d)
            if getattr(vectorstore, "index", None) is not None
            else emb_info["embedding_dim"]
        )
        manifest_payload = {
            "checksum": checksum,
            "doc_count": len(split_docs),
            "embedding_class": emb_info["embedding_class"],
            "embedding_name": emb_info["embedding_name"],
            "embedding_dim": index_dim,
        }
        manifest_path.write_text(
            json.dumps(manifest_payload, indent=2), encoding="utf-8"
        )
        return vectorstore

    def retrieve(self, query: str, top_k: int = 3) -> List[RagChunk]:
        """Retrieve top_k relevant chunks via FAISS or automatic TF-IDF fallback."""
        if not query or not query.strip() or top_k <= 0:
            return []

        if self.active_backend == "faiss" and self._vectorstore is not None:
            try:
                docs_and_dists = self._vectorstore.similarity_search_with_score(
                    query, k=top_k
                )
                results: List[RagChunk] = []
                for idx, (doc, dist) in enumerate(docs_and_dists, start=1):
                    # Convert L2 distance to bounded [0, 1] similarity score
                    similarity_score = round(1.0 / (1.0 + max(0.0, float(dist))), 4)
                    results.append(
                        RagChunk(
                            chunk_id=str(
                                doc.metadata.get("chunk_id", f"faiss_{idx:03d}")
                            ),
                            source_file=str(doc.metadata.get("source_file", "unknown")),
                            section_title=str(
                                doc.metadata.get("section_title", "Umum")
                            ),
                            content=doc.page_content,
                            score=similarity_score,
                            backend="faiss",
                        )
                    )
                results.sort(key=lambda item: item.score, reverse=True)
                return results[:top_k]
            except Exception as exc:
                self._vectorstore = None
                self.active_backend = "tfidf_fallback"
                self.fallback_reason = (
                    f"Pencarian FAISS gagal ({exc}); beralih ke retriever TF-IDF lokal."
                )

        tfidf_results = self._tfidf_retriever.retrieve(query, top_k=top_k)
        return [
            RagChunk(
                chunk_id=chunk.chunk_id,
                source_file=chunk.source_file,
                section_title=chunk.section_title,
                content=chunk.content,
                score=chunk.score,
                backend="tfidf_fallback",
            )
            for chunk in tfidf_results
        ]

    def add_pdf(self, pdf_path: str | Path) -> int:
        """Extract text from a user PDF and index it into TF-IDF and active FAISS store."""
        self._pdf_counter += 1
        raw_doc = _build_pdf_document(pdf_path, chunk_id=f"pdf_{self._pdf_counter:03d}")
        split_pdf_docs = split_umkm_documents([raw_doc])

        self._documents.extend(split_pdf_docs)
        self._tfidf_chunks.extend(_docs_to_tfidf_chunks(split_pdf_docs))
        self._tfidf_retriever = UMKMRetriever(self._tfidf_chunks)

        if self.active_backend == "faiss" and self._vectorstore is not None:
            try:
                self._vectorstore.add_documents(split_pdf_docs)
            except Exception as exc:
                self._vectorstore = None
                self.active_backend = "tfidf_fallback"
                self.fallback_reason = (
                    f"Penambahan PDF ke FAISS gagal ({exc}); "
                    f"beralih ke retriever TF-IDF lokal."
                )

        return len(split_pdf_docs)
