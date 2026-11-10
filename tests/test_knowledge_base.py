from pathlib import Path
import unittest
from src.knowledge_base import load_knowledge_base, UMKMRetriever, DocumentChunk

class TestKnowledgeBase(unittest.TestCase):
    def test_load_and_retrieve_knowledge_base(self):
        kb_dir = Path("data/knowledge_base")
        chunks = load_knowledge_base(kb_dir)
        self.assertGreaterEqual(len(chunks), 15)
        
        retriever = UMKMRetriever(chunks)
        results = retriever.retrieve("Berapa batas omzet bebas pajak PPh final UMKM orang pribadi?", top_k=3)
        self.assertEqual(len(results), 3)
        self.assertTrue(any("500" in r.content or "pajak" in r.source_file.lower() for r in results))
        self.assertGreaterEqual(results[0].score, results[1].score)

    def test_retrieve_empty_query(self):
        kb_dir = Path("data/knowledge_base")
        chunks = load_knowledge_base(kb_dir)
        retriever = UMKMRetriever(chunks)
        results = retriever.retrieve("   ", top_k=3)
        self.assertEqual(results, [])

    def test_document_chunk_structure(self):
        chunk = DocumentChunk(
            chunk_id="test_01",
            source_file="test.md",
            section_title="Testing",
            content="Isi konten uji coba",
            score=0.95
        )
        self.assertEqual(chunk.chunk_id, "test_01")
        self.assertEqual(chunk.score, 0.95)

if __name__ == "__main__":
    unittest.main()
