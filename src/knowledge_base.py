import re
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Set


@dataclass
class DocumentChunk:
    chunk_id: str
    source_file: str
    section_title: str
    content: str
    score: float = 0.0


def _clean_text(text: str) -> str:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(cleaned.split())


def _extract_tokens(text: str) -> List[str]:
    words = _clean_text(text).split()
    unigrams = [w for w in words if len(w) > 1]
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1)]
    return unigrams + bigrams


def load_knowledge_base(kb_dir: str | Path) -> List[DocumentChunk]:
    kb_path = Path(kb_dir)
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base directory '{kb_dir}' not found.")

    chunks: List[DocumentChunk] = []
    chunk_index = 1

    md_files = sorted(list(kb_path.glob("*.md")))
    for file_path in md_files:
        content = file_path.read_text(encoding="utf-8")
        sections = re.split(r"\n(?=##\s+)", content)
        
        main_title = file_path.stem
        if sections and sections[0].startswith("# "):
            header_lines = sections[0].split("\n")
            main_title = header_lines[0].replace("# ", "").strip()

        for section in sections:
            section_clean = section.strip()
            if not section_clean:
                continue

            section_title = main_title
            if section_clean.startswith("## "):
                lines = section_clean.split("\n", 1)
                section_title = lines[0].replace("## ", "").strip()
                body = lines[1].strip() if len(lines) > 1 else ""
            elif section_clean.startswith("# "):
                lines = section_clean.split("\n", 1)
                section_title = lines[0].replace("# ", "").strip()
                body = lines[1].strip() if len(lines) > 1 else ""
            else:
                body = section_clean

            if not body:
                continue

            full_chunk_text = f"Dokumen: {file_path.name}\nTopik: {section_title}\n\n{body}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"chunk_{chunk_index:03d}",
                    source_file=file_path.name,
                    section_title=section_title,
                    content=full_chunk_text,
                    score=0.0,
                )
            )
            chunk_index += 1

    return chunks


class UMKMRetriever:
    def __init__(self, chunks: List[DocumentChunk]):
        self.chunks = chunks
        self.doc_count = len(chunks)
        self.vocab: Dict[str, int] = {}
        self.doc_vectors: List[Dict[int, float]] = []
        self.doc_magnitudes: List[float] = []
        self._build_index()

    def _build_index(self):
        doc_freq: Dict[str, int] = {}
        doc_term_freqs: List[Dict[str, int]] = []

        for chunk in self.chunks:
            tokens = _extract_tokens(f"{chunk.section_title} {chunk.content}")
            tf: Dict[str, int] = {}
            seen: Set[str] = set()
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
                if t not in seen:
                    doc_freq[t] = doc_freq.get(t, 0) + 1
                    seen.add(t)
            doc_term_freqs.append(tf)

        self.vocab = {term: idx for idx, term in enumerate(sorted(doc_freq.keys()))}
        self.idf: Dict[int, float] = {}
        for term, df in doc_freq.items():
            t_idx = self.vocab[term]
            self.idf[t_idx] = math.log((1 + self.doc_count) / (1 + df)) + 1.0

        for tf in doc_term_freqs:
            vec: Dict[int, float] = {}
            sq_sum = 0.0
            for term, count in tf.items():
                t_idx = self.vocab[term]
                w = (1 + math.log(count)) * self.idf[t_idx]
                vec[t_idx] = w
                sq_sum += w * w
            self.doc_vectors.append(vec)
            self.doc_magnitudes.append(math.sqrt(sq_sum) if sq_sum > 0 else 1.0)

    def retrieve(self, query: str, top_k: int = 3) -> List[DocumentChunk]:
        query_clean = query.strip()
        if not query_clean or self.doc_count == 0:
            return []

        tokens = _extract_tokens(query_clean)
        if not tokens:
            return []

        q_tf: Dict[int, float] = {}
        for t in tokens:
            if t in self.vocab:
                t_idx = self.vocab[t]
                q_tf[t_idx] = q_tf.get(t_idx, 0.0) + 1.0

        if not q_tf:
            # Fallback jika tidak ada kata yang cocok di vocabulary
            return [
                DocumentChunk(
                    chunk_id=c.chunk_id,
                    source_file=c.source_file,
                    section_title=c.section_title,
                    content=c.content,
                    score=0.01,
                )
                for c in self.chunks[:top_k]
            ]

        q_vec: Dict[int, float] = {}
        q_sq_sum = 0.0
        for t_idx, count in q_tf.items():
            w = (1 + math.log(count)) * self.idf[t_idx]
            q_vec[t_idx] = w
            q_sq_sum += w * w
        q_mag = math.sqrt(q_sq_sum) if q_sq_sum > 0 else 1.0

        scored_chunks: List[DocumentChunk] = []
        for i, chunk in enumerate(self.chunks):
            dot_product = 0.0
            doc_v = self.doc_vectors[i]
            for t_idx, q_weight in q_vec.items():
                if t_idx in doc_v:
                    dot_product += q_weight * doc_v[t_idx]

            similarity = dot_product / (q_mag * self.doc_magnitudes[i])
            scored_chunks.append(
                DocumentChunk(
                    chunk_id=chunk.chunk_id,
                    source_file=chunk.source_file,
                    section_title=chunk.section_title,
                    content=chunk.content,
                    score=round(float(similarity), 4),
                )
            )

        scored_chunks.sort(key=lambda x: x.score, reverse=True)
        return scored_chunks[:top_k]
