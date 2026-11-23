from pathlib import Path
from typing import List
import hashlib

import pymupdf
import pytest
from langchain_core.embeddings import Embeddings, FakeEmbeddings

from src.rag_engine import (
    HybridRAGRetriever,
    RagChunk,
    extract_pdf_text,
    load_markdown_and_pdf_documents,
    split_umkm_documents,
)


KB_DIR = Path("data/knowledge_base")


class DeterministicFakeEmbeddings(FakeEmbeddings):
    """Deterministic FakeEmbeddings(size=16) using hashed token projections for repeatable FAISS tests."""

    def _embed_text(self, text: str) -> List[float]:
        vec = [0.0] * self.size
        tokens = [tok.strip(".,:;!?()[]{}\"'").lower() for tok in text.split()]
        for tok in tokens:
            if len(tok) < 2:
                continue
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = digest[0] % self.size
            sign = 1.0 if digest[1] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_text(text)


class BrokenEmbeddings(Embeddings):
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded for embedding model")

    def embed_query(self, text: str) -> List[float]:
        raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded for embedding model")


def _create_sample_pdf(path: Path, text: str) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def test_faiss_backend_with_fake_embeddings_and_pdf_ingestion(tmp_path: Path):
    index_dir = tmp_path / "faiss_index"
    embeddings = DeterministicFakeEmbeddings(size=16)
    retriever = HybridRAGRetriever(
        kb_dir=KB_DIR,
        index_dir=index_dir,
        embedding_model=embeddings,
        prefer_faiss=True,
    )

    assert retriever.active_backend == "faiss"
    assert retriever.fallback_reason is None
    assert (index_dir / "manifest.json").exists()

    pdf_path = _create_sample_pdf(
        tmp_path / "panduan_ekspor_kopi.pdf",
        (
            "Panduan Ekspor Kopi Arabika Gayo dan Bea Keluar UMKM 2026. "
            "Pelaku usaha kopi arabika gayo wajib melampirkan phytosanitary certificate "
            "dan surat keterangan asal sebelum pengiriman kontainer."
        ),
    )

    added_count = retriever.add_pdf(pdf_path)
    assert added_count >= 1

    results = retriever.retrieve("ekspor kopi arabika gayo phytosanitary certificate", top_k=3)
    assert len(results) == 3
    assert all(isinstance(r, RagChunk) for r in results)
    assert all(r.backend == "faiss" for r in results)
    assert results[0].score >= results[1].score >= results[2].score
    assert any(r.source_file == pdf_path.name for r in results)

    # Verify cached index reloads cleanly from disk on second initialization
    reloaded = HybridRAGRetriever(
        kb_dir=KB_DIR,
        index_dir=index_dir,
        embedding_model=embeddings,
        prefer_faiss=True,
    )
    assert reloaded.active_backend == "faiss"
    kb_results = reloaded.retrieve("PP 20 Tahun 2026 pajak UMKM omzet 500 juta", top_k=3)
    assert len(kb_results) == 3
    assert all(r.backend == "faiss" for r in kb_results)


def test_review_focus_fallback_when_api_key_missing_or_quota_error(tmp_path: Path):
    broken_retriever = HybridRAGRetriever(
        kb_dir=KB_DIR,
        index_dir=tmp_path / "broken_index",
        embedding_model=BrokenEmbeddings(),
        prefer_faiss=True,
    )

    assert broken_retriever.active_backend == "tfidf_fallback"
    assert broken_retriever.fallback_reason is not None
    assert "429" in broken_retriever.fallback_reason or "Quota" in broken_retriever.fallback_reason

    results = broken_retriever.retrieve(
        "Berapa tarif PPh final UMKM PP 20 Tahun 2026 dan aturan PMK 37 Tahun 2025?",
        top_k=3,
    )
    assert len(results) == 3
    assert any("04_pajak" in r.source_file for r in results)

    no_key_retriever = HybridRAGRetriever(
        kb_dir=KB_DIR,
        index_dir=tmp_path / "nokey_index",
        api_key=None,
        embedding_model=None,
        prefer_faiss=True,
    )
    assert no_key_retriever.active_backend == "tfidf_fallback"
    assert no_key_retriever.fallback_reason is not None
    no_key_results = no_key_retriever.retrieve("Batas omzet Rp500 juta PPh final", top_k=3)
    assert len(no_key_results) == 3
    assert any("04_pajak" in r.source_file for r in no_key_results)


def test_review_focus_empty_or_corrupt_pdf_raises_descriptive_error(tmp_path: Path):
    empty_pdf = tmp_path / "empty_scan.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(empty_pdf))
    doc.close()

    with pytest.raises(ValueError, match="PDF kosong"):
        extract_pdf_text(empty_pdf)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf file content %%%%")

    with pytest.raises(ValueError, match="Gagal membaca file PDF"):
        extract_pdf_text(corrupt_pdf)


def test_add_pdf_works_in_tfidf_fallback_mode(tmp_path: Path):
    retriever = HybridRAGRetriever(
        kb_dir=KB_DIR,
        index_dir=tmp_path / "tfidf_index",
        api_key=None,
        prefer_faiss=False,
    )
    assert retriever.active_backend == "tfidf_fallback"
    assert retriever.fallback_reason is not None

    pdf_path = _create_sample_pdf(
        tmp_path / "sop_haccp_rendang.pdf",
        (
            "Prosedur Sertifikasi HACCP Dapur Produksi Rendang Kemasan Vacuum 2026. "
            "Suhu sterilisasi retort pouch wajib mencapai 121 derajat Celcius selama 20 menit."
        ),
    )

    added = retriever.add_pdf(pdf_path)
    assert added >= 1

    results = retriever.retrieve("HACCP rendang kemasan vacuum retort pouch", top_k=3)
    assert len(results) == 3
    assert any(r.source_file == pdf_path.name for r in results)


def test_load_and_split_documents_preserves_metadata(tmp_path: Path):
    pdf_path = _create_sample_pdf(
        tmp_path / "lampiran_kur.pdf",
        "Informasi Kredit Usaha Rakyat KUR mikro plafon 100 juta rupiah bunga 6 persen.",
    )
    docs = load_markdown_and_pdf_documents(KB_DIR, extra_pdf_paths=[pdf_path])
    assert len(docs) >= 16

    split_docs = split_umkm_documents(docs, chunk_size=900, chunk_overlap=150)
    assert len(split_docs) >= len(docs)
    for d in split_docs:
        assert "source_file" in d.metadata
        assert "section_title" in d.metadata
        assert "chunk_id" in d.metadata


def test_add_pdf_falls_back_to_tfidf_if_embedding_fails_mid_session(tmp_path: Path):
    class FailAfterInitEmbeddings(DeterministicFakeEmbeddings):
        fail_on_add: bool = False

        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            if self.fail_on_add:
                raise RuntimeError("429 RESOURCE_EXHAUSTED during PDF upload")
            return super().embed_documents(texts)

    embeddings = FailAfterInitEmbeddings(size=16)
    retriever = HybridRAGRetriever(
        kb_dir=KB_DIR,
        index_dir=tmp_path / "mid_fail_index",
        embedding_model=embeddings,
        prefer_faiss=True,
    )
    assert retriever.active_backend == "faiss"

    embeddings.fail_on_add = True
    pdf_path = _create_sample_pdf(
        tmp_path / "panduan_kemasan_bambu.pdf",
        "Standar Ekspor Kerajinan Anyaman Bambu Tasikmalaya Bebas Jamur 2026.",
    )
    added = retriever.add_pdf(pdf_path)
    assert added >= 1
    assert retriever.active_backend == "tfidf_fallback"
    assert retriever.fallback_reason is not None

    results = retriever.retrieve("kerajinan anyaman bambu tasikmalaya", top_k=3)
    assert any(r.source_file == pdf_path.name for r in results)


def test_faiss_rebuilds_when_embedding_dimension_changes_on_same_index_dir(tmp_path: Path):
    shared_index_dir = tmp_path / "shared_faiss_index"

    retriever_16 = HybridRAGRetriever(
        kb_dir=KB_DIR,
        index_dir=shared_index_dir,
        embedding_model=DeterministicFakeEmbeddings(size=16),
        prefer_faiss=True,
    )
    assert retriever_16.active_backend == "faiss"
    results_16 = retriever_16.retrieve("PP 20 Tahun 2026 pajak UMKM", top_k=3)
    assert len(results_16) == 3
    assert all(r.backend == "faiss" for r in results_16)

    # Switch embedding dimension on the same index_dir; must rebuild cleanly instead of falling back
    retriever_32 = HybridRAGRetriever(
        kb_dir=KB_DIR,
        index_dir=shared_index_dir,
        embedding_model=DeterministicFakeEmbeddings(size=32),
        prefer_faiss=True,
    )
    assert retriever_32.active_backend == "faiss"
    assert retriever_32.fallback_reason is None
    results_32 = retriever_32.retrieve("PP 20 Tahun 2026 pajak UMKM", top_k=3)
    assert len(results_32) == 3
    assert all(r.backend == "faiss" for r in results_32)
    assert retriever_32.active_backend == "faiss"


def test_whitespace_api_key_falls_back_to_tfidf_without_api_call(tmp_path: Path):
    retriever = HybridRAGRetriever(
        kb_dir=KB_DIR,
        index_dir=tmp_path / "ws_index",
        api_key="   \t\n  ",
        embedding_model=None,
        prefer_faiss=True,
    )
    assert retriever.active_backend == "tfidf_fallback"
    assert retriever.fallback_reason is not None


