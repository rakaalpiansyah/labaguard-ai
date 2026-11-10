import os
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

from langchain_core.prompts import PromptTemplate
from src.knowledge_base import UMKMRetriever, DocumentChunk
from src.calculator import HPPCalculationResult, format_calculation_context


@dataclass
class ChatResponse:
    answer: str
    retrieved_chunks: List[DocumentChunk] = field(default_factory=list)
    prompt_used: str = ""
    latency_seconds: float = 0.0
    mode: str = "rag"


RAG_PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["context", "history", "question"],
    template="""Anda adalah SAPA-UMKM, konsultan profesional perizinan, perpajakan, dan strategi bisnis UMKM Indonesia.
Tugas Anda adalah memberikan jawaban yang akurat, terstruktur, berbasis dokumen rujukan resmi pemerintah di bawah ini, dan mudah dipahami oleh pelaku usaha mikro.

Pedoman Menjawab:
1. Utamakan fakta dan regulasi yang ada pada KONTEKS DOKUMEN RESMI UMKM.
2. Jika ada informasi spesifik seperti batas angka, nama portal, atau persyaratan, sebutkan secara jelas dan presisi.
3. Gunakan bahasa Indonesia yang santun, profesional, dan solutif.
4. Jika pertanyaan di luar domain UMKM/bisnis, tolak dengan sopan dan arahkan kembali ke topik perizinan, pajak, atau operasional UMKM.

---
KONTEKS DOKUMEN RESMI UMKM:
{context}
---

RIWAYAT PERCAKAPAN:
{history}

PERTANYAAN PENGGUNA:
{question}

JAWABAN KONSULTAN UMKM:""",
)


ZERO_SHOT_PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["history", "question"],
    template="""Anda adalah SAPA-UMKM, asisten AI untuk UMKM dan Bisnis di Indonesia.
Jawablah pertanyaan pengguna dengan pengetahuan umum Anda secara profesional, santun, dan terstruktur.

RIWAYAT PERCAKAPAN:
{history}

PERTANYAAN PENGGUNA:
{question}

JAWABAN:""",
)


FINANCIAL_ANALYSIS_PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["financial_context"],
    template="""Anda adalah konsultan keuangan dan analis bisnis UMKM Indonesia.
Berikut adalah data hasil kalkulasi Harga Pokok Penjualan (HPP) dan Titik Impas (BEP) suatu produk UMKM:

{financial_context}

Tugas Anda:
1. Berikan evaluasi objektif mengenai kelayakan harga jual dan tingkat margin keuntungan produk tersebut.
2. Analisis angka Break-Even Point (BEP): apakah target penjualan bulanan tersebut realistis dan apa dampaknya jika target tidak tercapai.
3. Berikan 3 rekomendasi taktis bagi pemilik usaha untuk mengefisiensikan biaya atau mengoptimalkan volume penjualan.

ANALISIS & REKOMENDASI STRATEGIS:""",
)


class UMKMChatbot:
    def __init__(
        self,
        retriever: UMKMRetriever,
        api_key: Optional[str] = None,
        model_name: str = "gemini-2.5-flash",
        client: Optional[Any] = None,
    ):
        self.retriever = retriever
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")

        if client is not None:
            self.client = client
        else:
            from google import genai
            self.client = genai.Client(api_key=self.api_key)

    def _format_history(self, chat_history: Optional[List[Dict[str, str]]]) -> str:
        if not chat_history:
            return "Tidak ada riwayat percakapan sebelumnya."
        lines = []
        for msg in chat_history[-6:]:
            role = "Pengguna" if msg.get("role") == "user" else "SAPA-UMKM"
            content = msg.get("content", "").strip()
            lines.append(f"{role}: {content}")
        return "\n".join(lines)

    def _call_model(self, prompt_text: str) -> str:
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt_text,
            )
            return response.text.strip() if hasattr(response, "text") and response.text else "Tidak ada respons dari model."
        except Exception as e:
            return f"Terjadi kesalahan saat memanggil LLM: {str(e)}"

    def ask(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        use_rag: bool = True,
        top_k: int = 3,
    ) -> ChatResponse:
        q_clean = question.strip()
        if not q_clean:
            return ChatResponse(
                answer="Silakan masukkan pertanyaan mengenai perizinan, legalitas, atau keuangan UMKM Anda.",
                retrieved_chunks=[],
                prompt_used="",
                latency_seconds=0.0,
                mode="empty_input",
            )

        start_time = time.time()
        history_str = self._format_history(chat_history)

        if use_rag:
            retrieved_chunks = self.retriever.retrieve(q_clean, top_k=top_k)
            context_blocks = []
            for idx, chunk in enumerate(retrieved_chunks, 1):
                context_blocks.append(
                    f"[{idx}] Sumber: {chunk.source_file} (Bagian: {chunk.section_title}, Skor: {chunk.score})\n{chunk.content}"
                )
            context_str = "\n\n".join(context_blocks)
            prompt_used = RAG_PROMPT_TEMPLATE.format(
                context=context_str,
                history=history_str,
                question=q_clean,
            )
            mode = "rag"
        else:
            retrieved_chunks = []
            prompt_used = ZERO_SHOT_PROMPT_TEMPLATE.format(
                history=history_str,
                question=q_clean,
            )
            mode = "zero_shot"

        answer = self._call_model(prompt_used)
        latency = round(time.time() - start_time, 3)

        return ChatResponse(
            answer=answer,
            retrieved_chunks=retrieved_chunks,
            prompt_used=prompt_used,
            latency_seconds=latency,
            mode=mode,
        )

    def analyze_financials(self, calc_result: HPPCalculationResult) -> ChatResponse:
        start_time = time.time()
        context_str = format_calculation_context(calc_result)
        prompt_used = FINANCIAL_ANALYSIS_PROMPT_TEMPLATE.format(
            financial_context=context_str
        )
        answer = self._call_model(prompt_used)
        latency = round(time.time() - start_time, 3)

        return ChatResponse(
            answer=answer,
            retrieved_chunks=[],
            prompt_used=prompt_used,
            latency_seconds=latency,
            mode="financial_analysis",
        )
