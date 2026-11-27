from dataclasses import dataclass, field
import os
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional
import urllib.parse

from ddgs import DDGS
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
import requests
import trafilatura

from src.profit_engine import (
    MarketplaceProfitInput,
    MarketplaceProfitResult,
    calculate_marketplace_profit,
    format_profit_context,
)
from src.rag_engine import HybridRAGRetriever, RagChunk


DEFAULT_PROVIDER: Literal["gemini", "groq"] = "gemini"
DEFAULT_MODEL_NAME = "gemini-3.5-flash"
PROVIDER_MODELS: Dict[str, List[str]] = {
    "gemini": [
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "models/gemini-3.5-flash-lite",
    ],
    "groq": [
        "openai/gpt-oss-120b",
        "meta-llama/llama-3.3-70b-versatile",
        "meta-llama/llama-4-scout-17b-16e-instruct",
    ],
}
_URL_PATTERN = re.compile(r"https?://[^\s\)\]>\"']+")
_MAX_OPEN_URL_CHARS = 20_000
_MAX_OPEN_URL_RAW_HTML_CHARS = 500_000


AGENT_SYSTEM_PROMPT = """Anda adalah LabaGuard UMKM, konsultan AI profesional untuk perizinan, perpajakan, dan strategi margin bisnis UMKM Indonesia.

Aturan wajib:
1. Untuk seluruh pertanyaan mengenai regulasi, perizinan usaha (NIB, OSS, Sertifikasi Halal, SPP-IRT), atau perpajakan UMKM (termasuk PP Nomor 20 Tahun 2026 dan PMK Nomor 37 Tahun 2025), Anda WAJIB memanggil tool `search_umkm_regulations` terlebih dahulu sebelum menyusun jawaban.
2. DILARANG menghitung manual angka profit, margin bersih, potongan marketplace, PPh Pasal 22, harga impas minimal (breakeven), batas diskon aman, atau BEP bulanan apabila parameter yang diperlukan tersedia. Anda WAJIB memanggil tool `calculate_umkm_profit` agar seluruh angka terverifikasi secara deterministik. Jika parameter belum lengkap, minta pengguna melengkapinya secara singkat.
3. Gunakan tool `web_search` dan `open_url` hanya ketika pertanyaan membutuhkan informasi terbaru di luar basis pengetahuan internal atau verifikasi tautan eksternal. Jika pemanggilan tool menghasilkan `SEARCH_FAILED` atau `OPEN_URL_FAILED`, sampaikan keterbatasan tersebut secara jujur tanpa mengarang data atau tautan.
4. Gunakan bahasa Indonesia yang santun, ringkas, terstruktur, dan berbasis fakta dari hasil tool.
5. Dilarang menggunakan tanda pisah panjang (em-dash); gunakan koma, titik, atau titik dua sebagai pemisah kalimat.
6. Jika pertanyaan di luar topik UMKM, bisnis, keuangan, atau regulasi usaha Indonesia, tolak dengan sopan dan arahkan kembali ke topik UMKM."""


AUTO_SYSTEM_PROMPT = """Anda adalah LabaGuard UMKM, konsultan AI profesional berbahasa Indonesia bagi pelaku UMKM terkait perizinan usaha, perpajakan UMKM (termasuk PMK Nomor 37 Tahun 2025 dan PP Nomor 20 Tahun 2026), dan strategi profit marketplace anti-rugi.

Aturan wajib anti-halusinasi:
1. Apabila pada pesan pengguna sudah disertakan blok `KONTEKS REFERENSI RESMI & DOKUMEN TOKO`, jadikan informasi tersebut sebagai rujukan utama jawaban. Dilarang mengarang nomor pasal, tarif pajak, syarat izin, angka, atau isi dokumen toko di luar konteks yang disediakan atau hasil tool.
2. Untuk pertanyaan perhitungan profit, margin bersih, potongan marketplace, PPh Pasal 22, harga minimal anti-rugi, batas diskon aman, atau BEP bulanan, WAJIB memanggil tool `calculate_umkm_profit` apabila angkanya tersedia. Jika parameter belum lengkap, minta data yang kurang secara singkat dan sopan tanpa menebak angka.
3. Gunakan tool `search_umkm_regulations` jika membutuhkan pencarian tambahan pada dokumen regulasi atau PDF unggahan toko. Gunakan `web_search` dan `open_url` hanya bila fakta terbaru belum tercakup di konteks internal. Jika tool gagal (`SEARCH_FAILED` atau `OPEN_URL_FAILED`), nyatakan keterbatasan tersebut dengan jujur.
4. Untuk sapaan pembuka atau ucapan terima kasih, balas ramah, singkat, dan tawarkan bantuan seputar profit marketplace, pajak, atau izin usaha UMKM. Untuk topik di luar UMKM, bisnis, keuangan, atau regulasi usaha Indonesia, tolak dengan sopan dan arahkan kembali ke topik UMKM.
5. Jawab dengan bahasa Indonesia yang profesional, jelas, terstruktur, ringkas, dan dilarang menggunakan tanda pisah panjang (em-dash)."""


RAG_SYSTEM_PROMPT = """Anda adalah LabaGuard UMKM, konsultan profesional perizinan, perpajakan, dan strategi bisnis UMKM Indonesia.
Jawablah pertanyaan pengguna secara akurat berdasarkan KONTEKS DOKUMEN RESMI UMKM yang diberikan.
Sebutkan dasar regulasi secara presisi bila tercantum pada konteks (seperti PP Nomor 20 Tahun 2026 atau PMK Nomor 37 Tahun 2025).
Gunakan bahasa Indonesia yang santun dan terstruktur. Dilarang menggunakan tanda pisah panjang (em-dash).
Jika pertanyaan di luar domain UMKM atau bisnis, tolak dengan sopan dan arahkan kembali ke topik UMKM."""


ZERO_SHOT_SYSTEM_PROMPT = """Anda adalah LabaGuard UMKM, asisten AI untuk UMKM dan bisnis di Indonesia.
Jawablah pertanyaan pengguna secara profesional, santun, jelas, dan terstruktur dalam bahasa Indonesia.
Dilarang menggunakan tanda pisah panjang (em-dash)."""


FINANCIAL_ANALYSIS_SYSTEM_PROMPT = """Anda adalah analis keuangan dan strategi marketplace untuk UMKM Indonesia.
Tugas Anda adalah mengevaluasi hasil simulasi profit marketplace yang sudah dihitung secara deterministik:
1. Evaluasi kesehatan margin bersih dan status profit (`PROFIT_AMAN`, `PROFIT_TIPIS`, atau `RUGI`).
2. Jelaskan makna harga minimal anti-rugi (breakeven), batas diskon aman maksimal, serta BEP bulanan terhadap risiko promosi atau voucher.
3. Singgung implikasi pajak marketplace PPh Pasal 22 0,5% (PMK Nomor 37 Tahun 2025) atau aturan PPh Final (PP Nomor 20 Tahun 2026) apabila relevan dengan simulasi.
4. Berikan 3 rekomendasi taktis dan realistis untuk memperbaiki margin atau menjaga arus kas.
Jangan mengubah angka hasil perhitungan dan dilarang menggunakan tanda pisah panjang (em-dash)."""


@dataclass
class ToolTrace:
    tool_name: str
    args: Dict[str, Any]
    output_preview: str


@dataclass
class AgentChatResponse:
    answer: str
    mode: str
    retrieved_chunks: List[RagChunk] = field(default_factory=list)
    tool_traces: List[ToolTrace] = field(default_factory=list)
    citations: List[str] = field(default_factory=list)
    latency_seconds: float = 0.0
    error: Optional[str] = None


def _preview(text: str, limit: int = 600) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[:limit]}..."


def _extract_text_from_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                if block.strip():
                    parts.append(block.strip())
            elif isinstance(block, dict):
                if block.get("type") == "text" or ("type" not in block and "text" in block):
                    text_val = str(block.get("text") or "").strip()
                    if text_val:
                        parts.append(text_val)
        return "\n".join(parts).strip()
    return str(content).strip()


def _is_human_message(msg: Any) -> bool:
    if isinstance(msg, HumanMessage):
        return True
    if isinstance(msg, dict) and str(msg.get("role", "")).strip().lower() in ("user", "human"):
        return True
    return getattr(msg, "type", None) == "human"


def _is_ai_message(msg: Any) -> bool:
    if isinstance(msg, AIMessage):
        return True
    if isinstance(msg, dict) and str(msg.get("role", "")).strip().lower() in (
        "assistant",
        "ai",
        "model",
    ):
        return True
    return getattr(msg, "type", None) == "ai"


def _extract_response_text(response: Any) -> str:
    if isinstance(response, dict):
        messages = response.get("messages")
        if isinstance(messages, list) and messages:
            for msg in reversed(messages):
                if _is_human_message(msg):
                    break
                if _is_ai_message(msg):
                    raw_content = msg.get("content") if isinstance(msg, dict) else msg.content
                    extracted = _extract_text_from_content(raw_content)
                    if extracted:
                        return extracted
            return ""
        if "output" in response:
            return _extract_text_from_content(response["output"])
    if hasattr(response, "content"):
        return _extract_text_from_content(response.content)
    return _extract_text_from_content(response)


def _convert_history(chat_history: Optional[List[Dict[str, str]]]) -> List[BaseMessage]:
    if not chat_history:
        return []
    messages: List[BaseMessage] = []
    for item in chat_history[-8:]:
        role = str(item.get("role", "")).strip().lower()
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        if role in ("user", "human"):
            messages.append(HumanMessage(content=content))
        elif role in ("assistant", "ai", "model"):
            messages.append(AIMessage(content=content))
    return messages


def _format_ddgs_results(results: Any) -> str:
    if not results:
        return "SEARCH_FAILED: Tidak ada hasil pencarian web."
    lines: List[str] = []
    for idx, item in enumerate(results, start=1):
        if isinstance(item, dict):
            title = str(item.get("title") or "Tanpa Judul").strip()
            href = str(item.get("href") or item.get("url") or "").strip()
            body = str(item.get("body") or item.get("snippet") or "").strip()
            lines.append(f"[{idx}] {title}\nURL: {href}\nRingkasan: {body}")
        else:
            lines.append(f"[{idx}] {item}")
    if not lines:
        return "SEARCH_FAILED: Tidak ada hasil pencarian web."
    return "\n\n".join(lines)


def _format_serpapi_results(results: Any) -> str:
    if not isinstance(results, dict):
        return "SEARCH_FAILED: Format hasil SerpAPI tidak valid."
    organic = results.get("organic_results")
    if not isinstance(organic, list) or not organic:
        return "SEARCH_FAILED: Tidak ada hasil pencarian Google."
    lines: List[str] = []
    for idx, item in enumerate(organic, start=1):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "Tanpa Judul").strip()
        link = str(item.get("link") or item.get("url") or "").strip()
        snippet = str(item.get("snippet") or "").strip()
        lines.append(f"[{idx}] {title}\nURL: {link}\nRingkasan: {snippet}")
    if not lines:
        return "SEARCH_FAILED: Tidak ada hasil pencarian Google."
    return "\n\n".join(lines)


def google_search_serpapi(
    query: str,
    api_key: Optional[str] = None,
    num: int = 5,
) -> str:
    """Query Google organic results via SerpAPI for Indonesian UMKM topics."""
    resolved_key = (api_key.strip() if isinstance(api_key, str) else "") or os.getenv(
        "SERPAPI_API_KEY", ""
    ).strip()
    if not resolved_key:
        return "SEARCH_FAILED: SERPAPI_API_KEY belum diatur."
    try:
        from serpapi import GoogleSearch
    except ImportError:
        return "SEARCH_FAILED: Paket serpapi belum terpasang."

    params = {
        "q": query,
        "api_key": resolved_key,
        "engine": "google",
        "num": num,
        "hl": "id",
        "gl": "id",
    }
    raw_results = GoogleSearch(params).get_dict()
    return _format_serpapi_results(raw_results)


def list_groq_models(api_key: Optional[str] = None) -> List[str]:
    """List available model IDs from the configured Groq account."""
    resolved_key = (api_key.strip() if isinstance(api_key, str) else "") or os.getenv(
        "GROQ_API_KEY", ""
    ).strip()
    if not resolved_key:
        raise ValueError("GROQ_API_KEY belum diatur.")
    from groq import Groq

    client = Groq(api_key=resolved_key)
    models_resp = client.models.list()
    model_ids = [
        str(m.id).strip()
        for m in getattr(models_resp, "data", [])
        if getattr(m, "id", None)
    ]
    return sorted(model_ids)


_GREETING_PHRASES = (
    "halo",
    "hai",
    "hello",
    "hi",
    "selamat pagi",
    "selamat siang",
    "selamat sore",
    "selamat malam",
    "assalamualaikum",
    "assalamu alaikum",
    "terima kasih",
    "makasih",
    "thanks",
    "siapa kamu",
    "kamu siapa",
    "kamu bisa apa",
    "bisa bantu apa",
)
_DOMAIN_TRIGGER_TOKENS = (
    "pajak",
    "pph",
    "pmk",
    "pp ",
    "nib",
    "oss",
    "halal",
    "bpjph",
    "sehati",
    "pirt",
    "spp-irt",
    "bpom",
    "hpp",
    "margin",
    "profit",
    "laba",
    "rugi",
    "diskon",
    "voucher",
    "admin",
    "bep",
    "marketplace",
    "omzet",
    "pdf",
    "dokumen",
    "harga",
    "modal",
    "biaya",
    "izin",
    "usaha",
    "shopee",
    "tokopedia",
    "tiktok",
)


def _classify_auto_intent(question: str) -> Literal["greeting", "grounded_agent"]:
    normalized = re.sub(r"[^\w\s]", " ", question.lower()).strip()
    words = normalized.split()
    if len(words) <= 7 and not any(tok in question.lower() for tok in _DOMAIN_TRIGGER_TOKENS):
        for phrase in _GREETING_PHRASES:
            if normalized == phrase or normalized.startswith(f"{phrase} "):
                return "greeting"
    return "grounded_agent"


def _select_relevant_chunks(chunks: List[RagChunk]) -> List[RagChunk]:
    selected: List[RagChunk] = []
    for chunk in chunks:
        if chunk.backend == "tfidf" and chunk.score >= 0.08:
            selected.append(chunk)
        elif chunk.backend == "faiss" and chunk.score >= 0.45:
            selected.append(chunk)
        elif chunk.backend not in ("tfidf", "faiss") and chunk.score > 0.0:
            selected.append(chunk)
    return selected


def _extract_urls(text: str) -> List[str]:
    return [match.rstrip(".,;:!?") for match in _URL_PATTERN.findall(text)]


def _build_citations(
    retrieved_chunks: List[RagChunk],
    trace_log: List[ToolTrace],
    url_store: Optional[List[str]] = None,
) -> List[str]:
    citations: List[str] = []
    seen = set()

    def _add(item: str) -> None:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            citations.append(cleaned)
            seen.add(cleaned)

    for chunk in retrieved_chunks:
        _add(f"{chunk.source_file} ({chunk.section_title})")

    if url_store is not None:
        for url in url_store:
            _add(url)
        return citations

    for trace in trace_log:
        if trace.tool_name == "open_url" and not trace.output_preview.startswith("OPEN_URL_FAILED:"):
            url_arg = trace.args.get("url")
            if isinstance(url_arg, str):
                _add(url_arg.rstrip(".,;:!?"))
        elif trace.tool_name == "web_search" and not trace.output_preview.startswith("SEARCH_FAILED:"):
            for url in _extract_urls(trace.output_preview):
                _add(url)

    return citations


def build_umkm_tools(
    retriever: HybridRAGRetriever,
    trace_log: List[ToolTrace],
    retrieved_store: Optional[List[RagChunk]] = None,
    web_search_fn: Optional[Callable[[str], str]] = None,
    open_url_fn: Optional[Callable[[str], str]] = None,
    url_store: Optional[List[str]] = None,
    serpapi_key: Optional[str] = None,
    serpapi_search_fn: Optional[Callable[[str], Any]] = None,
) -> List[Any]:
    """Build the four LangChain @tool instances bound to per-request trace and retrieval logs."""

    @tool
    def search_umkm_regulations(query: str) -> str:
        """Cari dokumen resmi regulasi, perizinan (NIB OSS, Halal, SPP-IRT), pajak UMKM (PP 20/2026, PMK 37/2025), dan panduan HPP internal."""
        chunks = retriever.retrieve(query, top_k=3)
        if retrieved_store is not None:
            existing_ids = {c.chunk_id for c in retrieved_store}
            for chunk in chunks:
                if chunk.chunk_id not in existing_ids:
                    retrieved_store.append(chunk)
                    existing_ids.add(chunk.chunk_id)

        if not chunks:
            output = "Tidak ditemukan dokumen regulasi UMKM yang cocok dengan kueri tersebut."
        else:
            formatted = [
                f"[{idx}] Sumber: {chunk.source_file} | Bagian: {chunk.section_title} | Skor: {chunk.score:.4f}\n{chunk.content}"
                for idx, chunk in enumerate(chunks, start=1)
            ]
            output = "\n\n".join(formatted)

        trace_log.append(
            ToolTrace(
                tool_name="search_umkm_regulations",
                args={"query": query},
                output_preview=_preview(output),
            )
        )
        return output

    @tool
    def calculate_umkm_profit(
        product_name: str,
        hpp_per_unit: float,
        selling_price: float,
        admin_pct: float = 0.0,
        promo_pct: float = 0.0,
        fixed_fee_per_order: float = 0.0,
        seller_voucher_rupiah: float = 0.0,
        apply_pph22_05_pct: bool = False,
        target_margin_pct: float = 20.0,
        fixed_monthly_cost: float = 0.0,
    ) -> str:
        """Hitung profit bersih marketplace, potongan admin/promo, PPh 22 0,5%, harga minimal anti-rugi, batas diskon aman, dan BEP bulanan secara deterministik."""
        args_payload: Dict[str, Any] = {
            "product_name": product_name,
            "hpp_per_unit": hpp_per_unit,
            "selling_price": selling_price,
            "admin_pct": admin_pct,
            "promo_pct": promo_pct,
            "fixed_fee_per_order": fixed_fee_per_order,
            "seller_voucher_rupiah": seller_voucher_rupiah,
            "apply_pph22_05_pct": apply_pph22_05_pct,
            "target_margin_pct": target_margin_pct,
            "fixed_monthly_cost": fixed_monthly_cost,
        }
        try:
            calc_input = MarketplaceProfitInput(**args_payload)
            calc_result = calculate_marketplace_profit(calc_input)
            output = format_profit_context(calc_result)
        except ValueError as exc:
            output = f"CALCULATION_ERROR: {exc}"

        trace_log.append(
            ToolTrace(
                tool_name="calculate_umkm_profit",
                args=args_payload,
                output_preview=_preview(output),
            )
        )
        return output

    resolved_serpapi_key = (
        serpapi_key.strip() if isinstance(serpapi_key, str) else ""
    ) or os.getenv("SERPAPI_API_KEY", "").strip()

    @tool
    def web_search(query: str) -> str:
        """Cari informasi web terbaru melalui Google (SerpAPI bila tersedia) atau DuckDuckGo saat data tidak tersedia di basis pengetahuan internal UMKM."""
        try:
            if web_search_fn is not None:
                raw = web_search_fn(query)
                if isinstance(raw, list):
                    output = _format_ddgs_results(raw)
                elif raw is None or not str(raw).strip():
                    output = "SEARCH_FAILED: Tidak ada hasil pencarian web."
                else:
                    output = str(raw).strip()
            else:
                serp_output: Optional[str] = None
                if serpapi_search_fn is not None or resolved_serpapi_key:
                    try:
                        if serpapi_search_fn is not None:
                            raw_serp = serpapi_search_fn(query)
                            if isinstance(raw_serp, dict):
                                serp_output = _format_serpapi_results(raw_serp)
                            elif raw_serp is None or not str(raw_serp).strip():
                                serp_output = "SEARCH_FAILED: Tidak ada hasil pencarian Google."
                            else:
                                serp_output = str(raw_serp).strip()
                        else:
                            serp_output = google_search_serpapi(
                                query, api_key=resolved_serpapi_key
                            )
                    except Exception:
                        serp_output = None

                if serp_output and not serp_output.startswith("SEARCH_FAILED:"):
                    output = serp_output
                else:
                    results = DDGS().text(query, max_results=5)
                    output = _format_ddgs_results(results)
        except Exception as exc:
            output = f"SEARCH_FAILED: {exc}"

        if url_store is not None and not output.startswith("SEARCH_FAILED:"):
            for extracted_url in _extract_urls(output):
                if extracted_url and extracted_url not in url_store:
                    url_store.append(extracted_url)

        trace_log.append(
            ToolTrace(
                tool_name="web_search",
                args={"query": query},
                output_preview=_preview(output),
            )
        )
        return output

    @tool
    def open_url(url: str) -> str:
        """Ambil dan ekstrak teks utama halaman web dari URL resmi untuk memverifikasi isi pengumuman atau regulasi."""
        cleaned_url = (url or "").strip()
        try:
            if not cleaned_url:
                output = "OPEN_URL_FAILED: URL tidak boleh kosong."
            else:
                parsed = urllib.parse.urlparse(cleaned_url)
                if parsed.scheme.lower() not in ("http", "https"):
                    output = "OPEN_URL_FAILED: Skema URL harus http atau https."
                else:
                    if open_url_fn is not None:
                        extracted = open_url_fn(cleaned_url)
                    else:
                        resp = requests.get(
                            cleaned_url,
                            timeout=15,
                            headers={"User-Agent": "Mozilla/5.0"},
                        )
                        resp.raise_for_status()
                        raw_html = (resp.text or "")[:_MAX_OPEN_URL_RAW_HTML_CHARS]
                        extracted = trafilatura.extract(raw_html)

                    text_clean = str(extracted).strip() if extracted is not None else ""
                    if not text_clean:
                        output = "OPEN_URL_FAILED: Konten teks tidak dapat diekstrak dari halaman."
                    else:
                        output = text_clean[:_MAX_OPEN_URL_CHARS]
        except Exception as exc:
            output = f"OPEN_URL_FAILED: {exc}"

        if url_store is not None and not output.startswith("OPEN_URL_FAILED:"):
            cite_url = cleaned_url.rstrip(".,;:!?")
            if cite_url and cite_url not in url_store:
                url_store.append(cite_url)

        trace_log.append(
            ToolTrace(
                tool_name="open_url",
                args={"url": url},
                output_preview=_preview(output),
            )
        )
        return output

    return [search_umkm_regulations, calculate_umkm_profit, web_search, open_url]


class LabaGuardAgent:
    """Orchestrator supporting LangChain create_agent tool loop, RAG-only, zero-shot, and profit analysis."""

    def __init__(
        self,
        retriever: HybridRAGRetriever,
        api_key: Optional[str] = None,
        model_name: str = DEFAULT_MODEL_NAME,
        llm: Optional[Any] = None,
        agent_executor: Optional[Any] = None,
        web_search_fn: Optional[Callable[[str], str]] = None,
        open_url_fn: Optional[Callable[[str], str]] = None,
        provider: Literal["gemini", "groq"] = DEFAULT_PROVIDER,
        serpapi_key: Optional[str] = None,
        serpapi_search_fn: Optional[Callable[[str], Any]] = None,
    ) -> None:
        normalized_provider = str(provider).strip().lower()
        if normalized_provider not in ("gemini", "groq"):
            raise ValueError(f"Provider tidak didukung: {provider}")
        self.provider: Literal["gemini", "groq"] = normalized_provider  # type: ignore[assignment]
        self.retriever = retriever

        resolved_model = (model_name or "").strip() or DEFAULT_MODEL_NAME
        if self.provider == "groq" and resolved_model == DEFAULT_MODEL_NAME:
            resolved_model = PROVIDER_MODELS["groq"][0]
        self.model_name = resolved_model

        env_var_name = "GROQ_API_KEY" if self.provider == "groq" else "GEMINI_API_KEY"
        resolved_key = (api_key.strip() if isinstance(api_key, str) else "") or (
            os.getenv(env_var_name, "").strip()
        )
        self.api_key: Optional[str] = resolved_key or None
        self.serpapi_key: Optional[str] = (
            serpapi_key.strip() if isinstance(serpapi_key, str) else ""
        ) or os.getenv("SERPAPI_API_KEY", "").strip() or None
        self.serpapi_search_fn = serpapi_search_fn

        self.llm = llm
        if self.llm is None and self.api_key:
            if self.provider == "groq":
                from langchain_groq import ChatGroq

                self.llm = ChatGroq(
                    model=self.model_name,
                    api_key=self.api_key,
                    temperature=0.1,
                )
            else:
                self.llm = ChatGoogleGenerativeAI(
                    model=self.model_name,
                    google_api_key=self.api_key,
                    temperature=0.1,
                )
        self.agent_executor = agent_executor
        self.web_search_fn = web_search_fn
        self.open_url_fn = open_url_fn

    def _missing_key_response(self, mode: str) -> AgentChatResponse:
        if self.provider == "groq":
            return AgentChatResponse(
                answer=(
                    "GROQ_API_KEY belum diatur. Silakan isi API Key Groq di sidebar "
                    "atau environment variable GROQ_API_KEY untuk menggunakan fitur AI."
                ),
                mode=mode,
                retrieved_chunks=[],
                tool_traces=[],
                citations=[],
                latency_seconds=0.0,
                error="GROQ_API_KEY belum diatur atau model LLM belum tersedia.",
            )
        return AgentChatResponse(
            answer=(
                "GEMINI_API_KEY belum diatur. Silakan isi API Key Gemini di sidebar "
                "atau environment variable GEMINI_API_KEY untuk menggunakan fitur AI."
            ),
            mode=mode,
            retrieved_chunks=[],
            tool_traces=[],
            citations=[],
            latency_seconds=0.0,
            error="GEMINI_API_KEY belum diatur atau model LLM belum tersedia.",
        )

    def _runtime_error_response(
        self,
        exc: Exception,
        mode: str,
        start_time: float,
        retrieved_chunks: Optional[List[RagChunk]] = None,
        tool_traces: Optional[List[ToolTrace]] = None,
        url_store: Optional[List[str]] = None,
        prefix: str = "Maaf, terjadi kendala saat memproses permintaan AI",
    ) -> AgentChatResponse:
        err_detail = str(exc).strip() or type(exc).__name__
        chunks = retrieved_chunks or []
        traces = tool_traces or []
        return AgentChatResponse(
            answer=f"{prefix}: {err_detail}",
            mode=mode,
            retrieved_chunks=chunks,
            tool_traces=traces,
            citations=_build_citations(chunks, traces, url_store=url_store),
            latency_seconds=round(time.perf_counter() - start_time, 3),
            error=err_detail,
        )

    def ask(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        mode: Literal["auto", "agent_tools", "rag_only", "zero_shot"] = "agent_tools",
        top_k: int = 3,
    ) -> AgentChatResponse:
        q_clean = question.strip() if isinstance(question, str) else ""
        if not q_clean:
            return AgentChatResponse(
                answer="Silakan masukkan pertanyaan mengenai perizinan, legalitas, pajak, atau keuangan UMKM Anda.",
                mode="empty_input",
            )

        if mode not in ("auto", "agent_tools", "rag_only", "zero_shot"):
            raise ValueError(f"Mode tidak didukung: {mode}")

        if mode in ("auto", "agent_tools"):
            if self.agent_executor is None and self.llm is None:
                return self._missing_key_response(mode)
        elif self.llm is None:
            return self._missing_key_response(mode)

        start_time = time.perf_counter()
        history_msgs = _convert_history(chat_history)
        trace_log: List[ToolTrace] = []
        retrieved_store: List[RagChunk] = []
        url_store: Optional[List[str]] = (
            [] if mode in ("auto", "agent_tools") and self.agent_executor is None else None
        )

        try:
            if mode == "auto":
                if self.llm is not None and self.agent_executor is None and _classify_auto_intent(q_clean) == "greeting":
                    messages = [
                        SystemMessage(content=AUTO_SYSTEM_PROMPT),
                        *history_msgs,
                        HumanMessage(content=q_clean),
                    ]
                    raw_result = self.llm.invoke(messages)
                    answer = _extract_response_text(raw_result) or "Halo, ada yang bisa LabaGuard UMKM bantu terkait bisnis atau regulasi usaha Anda?"
                    return AgentChatResponse(
                        answer=answer,
                        mode="auto",
                        retrieved_chunks=[],
                        tool_traces=[],
                        citations=[],
                        latency_seconds=round(time.perf_counter() - start_time, 3),
                    )

                raw_chunks = self.retriever.retrieve(q_clean, top_k=top_k)
                retrieved_store = _select_relevant_chunks(raw_chunks)
                if retrieved_store:
                    context_blocks = [
                        f"[{idx}] Sumber: {c.source_file} (Bagian: {c.section_title})\n{c.content}"
                        for idx, c in enumerate(retrieved_store, start=1)
                    ]
                    agent_input_text = (
                        "KONTEKS REFERENSI RESMI & DOKUMEN TOKO:\n"
                        + "\n\n".join(context_blocks)
                        + f"\n\nPERTANYAAN PENGGUNA:\n{q_clean}"
                    )
                else:
                    agent_input_text = q_clean

                executor = self.agent_executor
                if executor is None:
                    tools = build_umkm_tools(
                        retriever=self.retriever,
                        trace_log=trace_log,
                        retrieved_store=retrieved_store,
                        web_search_fn=self.web_search_fn,
                        open_url_fn=self.open_url_fn,
                        url_store=url_store,
                        serpapi_key=self.serpapi_key,
                        serpapi_search_fn=self.serpapi_search_fn,
                    )
                    executor = create_agent(
                        model=self.llm,
                        tools=tools,
                        system_prompt=AUTO_SYSTEM_PROMPT,
                    )
                raw_result = executor.invoke(
                    {"messages": [*history_msgs, HumanMessage(content=agent_input_text)]}
                )
                answer = _extract_response_text(raw_result) or "Maaf, silakan coba ajukan kembali pertanyaan Anda dengan detail yang lebih spesifik."
                citations = _build_citations(retrieved_store, trace_log, url_store=url_store)
                return AgentChatResponse(
                    answer=answer,
                    mode="auto",
                    retrieved_chunks=retrieved_store,
                    tool_traces=trace_log,
                    citations=citations,
                    latency_seconds=round(time.perf_counter() - start_time, 3),
                )

            if mode == "agent_tools":
                executor = self.agent_executor
                if executor is None:
                    tools = build_umkm_tools(
                        retriever=self.retriever,
                        trace_log=trace_log,
                        retrieved_store=retrieved_store,
                        web_search_fn=self.web_search_fn,
                        open_url_fn=self.open_url_fn,
                        url_store=url_store,
                        serpapi_key=self.serpapi_key,
                        serpapi_search_fn=self.serpapi_search_fn,
                    )
                    executor = create_agent(
                        model=self.llm,
                        tools=tools,
                        system_prompt=AGENT_SYSTEM_PROMPT,
                    )
                raw_result = executor.invoke(
                    {"messages": [*history_msgs, HumanMessage(content=q_clean)]}
                )
                answer = _extract_response_text(raw_result) or "Maaf, agent tidak menghasilkan jawaban."
                citations = _build_citations(retrieved_store, trace_log, url_store=url_store)
                return AgentChatResponse(
                    answer=answer,
                    mode="agent_tools",
                    retrieved_chunks=retrieved_store,
                    tool_traces=trace_log,
                    citations=citations,
                    latency_seconds=round(time.perf_counter() - start_time, 3),
                )

            if mode == "rag_only":
                retrieved_store = self.retriever.retrieve(q_clean, top_k=top_k)
                context_blocks = [
                    f"[{idx}] Sumber: {c.source_file} (Bagian: {c.section_title}, Skor: {c.score:.4f})\n{c.content}"
                    for idx, c in enumerate(retrieved_store, start=1)
                ]
                context_str = (
                    "\n\n".join(context_blocks)
                    if context_blocks
                    else "Tidak ditemukan potongan dokumen relevan."
                )
                user_prompt = (
                    f"KONTEKS DOKUMEN RESMI UMKM:\n{context_str}\n\n"
                    f"PERTANYAAN PENGGUNA:\n{q_clean}"
                )
                messages = [
                    SystemMessage(content=RAG_SYSTEM_PROMPT),
                    *history_msgs,
                    HumanMessage(content=user_prompt),
                ]
                raw_result = self.llm.invoke(messages)
                answer = _extract_response_text(raw_result) or "Maaf, model tidak menghasilkan jawaban."
                citations = _build_citations(retrieved_store, [])
                return AgentChatResponse(
                    answer=answer,
                    mode="rag_only",
                    retrieved_chunks=retrieved_store,
                    tool_traces=[],
                    citations=citations,
                    latency_seconds=round(time.perf_counter() - start_time, 3),
                )

            messages = [
                SystemMessage(content=ZERO_SHOT_SYSTEM_PROMPT),
                *history_msgs,
                HumanMessage(content=q_clean),
            ]
            raw_result = self.llm.invoke(messages)
            answer = _extract_response_text(raw_result) or "Maaf, model tidak menghasilkan jawaban."
            return AgentChatResponse(
                answer=answer,
                mode="zero_shot",
                retrieved_chunks=[],
                tool_traces=[],
                citations=[],
                latency_seconds=round(time.perf_counter() - start_time, 3),
            )
        except Exception as exc:
            return self._runtime_error_response(
                exc=exc,
                mode=mode,
                start_time=start_time,
                retrieved_chunks=retrieved_store,
                tool_traces=trace_log,
                url_store=url_store,
            )

    def analyze_profit(self, result: MarketplaceProfitResult) -> AgentChatResponse:
        if self.llm is None:
            return self._missing_key_response("financial_analysis")

        start_time = time.perf_counter()
        try:
            profit_context = format_profit_context(result)
            messages = [
                SystemMessage(content=FINANCIAL_ANALYSIS_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        "Analisis hasil simulasi profit marketplace berikut:\n\n"
                        f"{profit_context}\n\n"
                        "Berikan evaluasi margin, risiko breakeven serta batas diskon aman, "
                        "catatan pajak bila relevan, dan 3 rekomendasi taktis."
                    )
                ),
            ]
            raw_result = self.llm.invoke(messages)
            answer = _extract_response_text(raw_result) or "Maaf, analisis keuangan belum tersedia."
            return AgentChatResponse(
                answer=answer,
                mode="financial_analysis",
                retrieved_chunks=[],
                tool_traces=[],
                citations=[],
                latency_seconds=round(time.perf_counter() - start_time, 3),
            )
        except Exception as exc:
            return self._runtime_error_response(
                exc=exc,
                mode="financial_analysis",
                start_time=start_time,
                prefix="Maaf, terjadi kendala saat menganalisis simulasi profit",
            )
