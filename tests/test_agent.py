from pathlib import Path
from typing import Any, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import pytest
import requests

import src.agent as agent_module
from src.agent import (
    AGENT_SYSTEM_PROMPT,
    AgentChatResponse,
    LabaGuardAgent,
    ToolTrace,
    build_umkm_tools,
)
from src.profit_engine import MarketplaceProfitInput, calculate_marketplace_profit
from src.rag_engine import HybridRAGRetriever


KB_DIR = Path("data/knowledge_base")


class StubLLM:
    """Minimal chat model stub recording received messages and returning configurable AIMessage."""

    def __init__(self, reply: Any = "Simulasi jawaban LLM UMKM.") -> None:
        self.reply = reply
        self.calls: List[Any] = []

    def invoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        self.calls.append(messages)
        if isinstance(self.reply, AIMessage):
            return self.reply
        return AIMessage(content=self.reply)


class StubAgentExecutor:
    """Stub executor simulating LangChain create_agent dict output."""

    def __init__(self, content: Any) -> None:
        self.content = content
        self.payloads: List[Any] = []

    def invoke(self, payload: Any, **kwargs: Any) -> dict:
        self.payloads.append(payload)
        return {
            "messages": [
                HumanMessage(content="pertanyaan"),
                AIMessage(content=self.content),
            ]
        }


class ToolCallingStubChatModel(BaseChatModel):
    """BaseChatModel stub that triggers a real tool call once before producing final text."""

    tool_name: str = "search_umkm_regulations"
    tool_args: dict = {"query": "PP 20 Tahun 2026 PPh Final UMKM"}
    final_text: str = "Menurut PP 20 Tahun 2026, WPOP mendapat tarif PPh Final 0,5% permanen."
    turn: int = 0

    @property
    def _llm_type(self) -> str:
        return "tool-calling-stub"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ToolCallingStubChatModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.turn += 1
        if self.turn == 1:
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": self.tool_name,
                        "args": self.tool_args,
                        "id": "call_umkm_1",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            msg = AIMessage(content=[{"type": "text", "text": self.final_text}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _make_local_retriever() -> HybridRAGRetriever:
    return HybridRAGRetriever(
        kb_dir=KB_DIR,
        prefer_faiss=False,
    )


def test_tools_calculate_profit_and_search_regulations():
    retriever = _make_local_retriever()
    trace_log: List[ToolTrace] = []
    chunks_buf = []

    tools = build_umkm_tools(
        retriever=retriever,
        trace_log=trace_log,
        retrieved_store=chunks_buf,
    )
    tool_map = {t.name: t for t in tools}
    assert set(tool_map.keys()) == {
        "search_umkm_regulations",
        "calculate_umkm_profit",
        "web_search",
        "open_url",
    }

    profit_output = tool_map["calculate_umkm_profit"].invoke(
        {
            "product_name": "Sambal Roa Kemasan",
            "hpp_per_unit": 18_000,
            "selling_price": 40_000,
            "admin_pct": 8.0,
            "promo_pct": 4.5,
            "fixed_fee_per_order": 1_250,
            "seller_voucher_rupiah": 0,
            "apply_pph22_05_pct": True,
            "target_margin_pct": 25.0,
            "fixed_monthly_cost": 1_500_000,
        }
    )
    assert "15,550" in profit_output
    assert "Sambal Roa Kemasan" in profit_output
    assert len(trace_log) == 1
    assert trace_log[0].tool_name == "calculate_umkm_profit"
    assert trace_log[0].args["product_name"] == "Sambal Roa Kemasan"

    err_output = tool_map["calculate_umkm_profit"].invoke(
        {
            "product_name": "Produk Invalid",
            "hpp_per_unit": 10_000,
            "selling_price": 15_000,
            "seller_voucher_rupiah": 15_000,
        }
    )
    assert "CALCULATION_ERROR" in err_output
    assert len(trace_log) == 2

    reg_output = tool_map["search_umkm_regulations"].invoke(
        {"query": "tarif PPh final PP 20 Tahun 2026 dan PMK 37 Tahun 2025"}
    )
    assert "04_pajak_umkm_pp20_2026_pmk37_2025.md" in reg_output
    assert len(chunks_buf) == 3
    assert trace_log[-1].tool_name == "search_umkm_regulations"

    # Calling the same query again must not duplicate chunk_ids in retrieved_store
    tool_map["search_umkm_regulations"].invoke(
        {"query": "tarif PPh final PP 20 Tahun 2026 dan PMK 37 Tahun 2025"}
    )
    chunk_ids = [c.chunk_id for c in chunks_buf]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_review_focus_web_search_failure_returns_safe_message(monkeypatch: pytest.MonkeyPatch):
    retriever = _make_local_retriever()
    trace_log: List[ToolTrace] = []

    class FailingDDGS:
        def text(self, query: str, max_results: int = 5):
            raise ConnectionError("DNS resolution failed")

    monkeypatch.setattr(agent_module, "DDGS", FailingDDGS)

    def failing_requests_get(*args: Any, **kwargs: Any):
        raise requests.Timeout("Request timed out after 15s")

    monkeypatch.setattr(agent_module.requests, "get", failing_requests_get)

    tools = build_umkm_tools(retriever=retriever, trace_log=trace_log)
    tool_map = {t.name: t for t in tools}

    search_out = tool_map["web_search"].invoke({"query": "aturan pajak UMKM 2026"})
    assert "SEARCH_FAILED" in search_out
    assert "DNS resolution failed" in search_out
    assert trace_log[-1].tool_name == "web_search"

    url_out = tool_map["open_url"].invoke({"url": "https://pajak.go.id/contoh"})
    assert "OPEN_URL_FAILED" in url_out
    assert trace_log[-1].tool_name == "open_url"

    # Also check empty web search result and empty extracted HTML via injected functions
    empty_tools = build_umkm_tools(
        retriever=retriever,
        trace_log=trace_log,
        web_search_fn=lambda q: "   ",
        open_url_fn=lambda u: "",
    )
    empty_map = {t.name: t for t in empty_tools}
    assert "SEARCH_FAILED" in empty_map["web_search"].invoke({"query": "kosong"})
    assert "OPEN_URL_FAILED" in empty_map["open_url"].invoke({"url": "https://example.com"})


def test_agent_modes_and_financial_analysis():
    retriever = _make_local_retriever()
    stub_llm = StubLLM(reply=[{"type": "text", "text": "Analisis UMKM terverifikasi."}])
    stub_executor = StubAgentExecutor(
        content=[
            {"type": "text", "text": "Berdasarkan regulasi terbaru:"},
            {"type": "text", "text": "PPh Final 0,5% berlaku permanen bagi WPOP."},
        ]
    )

    agent = LabaGuardAgent(
        retriever=retriever,
        llm=stub_llm,
        agent_executor=stub_executor,
    )

    history = [
        {"role": "user", "content": "Saya punya usaha keripik."},
        {"role": "assistant", "content": "Baik, ada yang bisa saya bantu?"},
    ]

    agent_resp = agent.ask(
        "Bagaimana aturan PPh Final UMKM 2026?",
        chat_history=history,
        mode="agent_tools",
    )
    assert isinstance(agent_resp, AgentChatResponse)
    assert agent_resp.mode == "agent_tools"
    assert "PPh Final 0,5% berlaku permanen bagi WPOP." in agent_resp.answer
    assert agent_resp.error is None
    assert agent_resp.latency_seconds >= 0.0
    assert len(stub_executor.payloads) == 1
    assert len(stub_executor.payloads[0]["messages"]) == 3

    rag_resp = agent.ask(
        "Bagaimana aturan PPh Pasal 22 marketplace PMK 37 Tahun 2025?",
        chat_history=history,
        mode="rag_only",
        top_k=3,
    )
    assert rag_resp.mode == "rag_only"
    assert len(rag_resp.retrieved_chunks) == 3
    assert len(rag_resp.citations) > 0
    assert "04_pajak_umkm_pp20_2026_pmk37_2025.md" in " ".join(rag_resp.citations)
    assert rag_resp.answer == "Analisis UMKM terverifikasi."
    assert rag_resp.error is None

    zero_resp = agent.ask(
        "Apa tips menaikkan repeat order?",
        chat_history=history,
        mode="zero_shot",
    )
    assert zero_resp.mode == "zero_shot"
    assert zero_resp.retrieved_chunks == []
    assert zero_resp.tool_traces == []
    assert zero_resp.citations == []
    assert zero_resp.answer == "Analisis UMKM terverifikasi."
    assert zero_resp.error is None

    calc = calculate_marketplace_profit(
        MarketplaceProfitInput(
            product_name="Sambal Roa Kemasan",
            hpp_per_unit=18_000,
            selling_price=40_000,
            admin_pct=8.0,
            promo_pct=4.5,
            fixed_fee_per_order=1_250,
            apply_pph22_05_pct=True,
            target_margin_pct=25.0,
            fixed_monthly_cost=1_500_000,
        )
    )
    fin_resp = agent.analyze_profit(calc)
    assert fin_resp.mode == "financial_analysis"
    assert fin_resp.answer == "Analisis UMKM terverifikasi."
    assert fin_resp.error is None
    last_call_text = "\n".join(str(m.content) for m in stub_llm.calls[-1])
    assert "Sambal Roa Kemasan" in last_call_text
    assert "15,550.00" in last_call_text


def test_real_create_agent_loop_populates_traces_chunks_and_citations():
    retriever = _make_local_retriever()
    tool_llm = ToolCallingStubChatModel()
    agent = LabaGuardAgent(
        retriever=retriever,
        llm=tool_llm,
        web_search_fn=lambda q: "[1] Info Pajak\nURL: https://pajak.go.id/info\nRingkasan: PP 20/2026",
    )

    resp = agent.ask("Jelaskan PPh Final PP 20 Tahun 2026 untuk WPOP.", mode="agent_tools")
    assert resp.mode == "agent_tools"
    assert resp.error is None
    assert "WPOP" in resp.answer
    assert len(resp.tool_traces) == 1
    assert resp.tool_traces[0].tool_name == "search_umkm_regulations"
    assert len(resp.retrieved_chunks) == 3
    assert any("04_pajak_umkm_pp20_2026_pmk37_2025.md" in c for c in resp.citations)


def test_missing_api_key_returns_safe_error_response(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    retriever = _make_local_retriever()
    agent = LabaGuardAgent(retriever=retriever, api_key=None)

    for mode in ("agent_tools", "rag_only", "zero_shot"):
        resp = agent.ask("Bagaimana cara mengurus NIB OSS?", mode=mode)
        assert isinstance(resp, AgentChatResponse)
        assert resp.error is not None
        assert "GEMINI_API_KEY" in resp.error
        assert resp.answer

    calc = calculate_marketplace_profit(
        MarketplaceProfitInput(
            product_name="Keripik Pisang",
            hpp_per_unit=10_000,
            selling_price=20_000,
        )
    )
    fin_resp = agent.analyze_profit(calc)
    assert isinstance(fin_resp, AgentChatResponse)
    assert fin_resp.mode == "financial_analysis"
    assert fin_resp.error is not None
    assert "GEMINI_API_KEY" in fin_resp.error
    assert fin_resp.answer


def test_system_prompt_constraints_and_no_em_dash():
    assert "calculate_umkm_profit" in AGENT_SYSTEM_PROMPT
    assert "search_umkm_regulations" in AGENT_SYSTEM_PROMPT
    assert "\u2014" not in AGENT_SYSTEM_PROMPT
    assert "\u2014" not in Path("src/agent.py").read_text(encoding="utf-8")


def test_web_search_ddgs_open_url_truncation_and_url_citations(monkeypatch: pytest.MonkeyPatch):
    retriever = _make_local_retriever()
    trace_log: List[ToolTrace] = []

    class SuccessDDGS:
        def text(self, query: str, max_results: int = 5):
            return [
                {
                    "title": "PMK 37 Tahun 2025 DJP",
                    "href": "https://pajak.go.id/pmk-37-2025",
                    "body": "Ketentuan PPh Pasal 22 marketplace 0,5 persen.",
                }
            ]

    class FakeResponse:
        text = "<html><body><p>Artikel pajak</p></body></html>"

        def raise_for_status(self) -> None:
            return None

    long_article = "A" * 25_000
    monkeypatch.setattr(agent_module, "DDGS", SuccessDDGS)
    monkeypatch.setattr(agent_module.requests, "get", lambda *a, **kw: FakeResponse())
    monkeypatch.setattr(agent_module.trafilatura, "extract", lambda html: long_article)

    tools = build_umkm_tools(retriever=retriever, trace_log=trace_log)
    tool_map = {t.name: t for t in tools}

    search_out = tool_map["web_search"].invoke({"query": "PMK 37 2025"})
    assert "https://pajak.go.id/pmk-37-2025" in search_out
    assert "PMK 37 Tahun 2025 DJP" in search_out

    url_out = tool_map["open_url"].invoke({"url": "https://pajak.go.id/pmk-37-2025"})
    assert len(url_out) == 20_000

    # Verify URL citations are extracted in agent_tools loop when open_url runs
    web_tool_llm = ToolCallingStubChatModel(
        tool_name="open_url",
        tool_args={"url": "https://pajak.go.id/pmk-37-2025"},
        final_text="Ringkasan resmi dari pajak.go.id.",
    )
    agent = LabaGuardAgent(retriever=retriever, llm=web_tool_llm)
    resp = agent.ask("Cek tautan pajak.go.id", mode="agent_tools")
    assert resp.error is None
    assert "https://pajak.go.id/pmk-37-2025" in resp.citations


def test_default_llm_initialization_uses_gemini_3_5_flash(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    retriever = _make_local_retriever()
    agent = LabaGuardAgent(retriever=retriever, api_key="dummy-offline-test-key")
    assert agent.llm is not None
    assert agent.model_name == "gemini-3.5-flash"
    assert getattr(agent.llm, "model", None) == "gemini-3.5-flash"
    assert getattr(agent.llm, "temperature", None) == 0.1


def test_runtime_exceptions_return_safe_error_response_without_crashing():
    retriever = _make_local_retriever()

    class FailingLLM:
        def __init__(self, exc: Exception) -> None:
            self.exc = exc

        def invoke(self, messages: Any, **kwargs: Any) -> AIMessage:
            raise self.exc

    class FailingAgentExecutor:
        def __init__(self, exc: Exception) -> None:
            self.exc = exc

        def invoke(self, payload: Any, **kwargs: Any) -> dict:
            raise self.exc

    quota_err = RuntimeError("429 RESOURCE_EXHAUSTED: Gemini API quota exceeded")
    agent_failing_llm = LabaGuardAgent(
        retriever=retriever,
        llm=FailingLLM(quota_err),
        agent_executor=FailingAgentExecutor(ConnectionError("Executor timeout")),
    )

    # agent_tools mode with failing agent_executor
    agent_resp = agent_failing_llm.ask("Bagaimana aturan NIB OSS?", mode="agent_tools")
    assert isinstance(agent_resp, AgentChatResponse)
    assert agent_resp.mode == "agent_tools"
    assert agent_resp.error is not None and "Executor timeout" in agent_resp.error
    assert "kendala" in agent_resp.answer.lower()
    assert agent_resp.latency_seconds >= 0.0

    # rag_only mode preserves retrieved_chunks and citations even when llm.invoke fails
    rag_resp = agent_failing_llm.ask("Apa aturan PPh Final PP 20 Tahun 2026?", mode="rag_only", top_k=3)
    assert isinstance(rag_resp, AgentChatResponse)
    assert rag_resp.mode == "rag_only"
    assert rag_resp.error is not None and "429 RESOURCE_EXHAUSTED" in rag_resp.error
    assert len(rag_resp.retrieved_chunks) == 3
    assert len(rag_resp.citations) > 0
    assert "kendala" in rag_resp.answer.lower()
    assert rag_resp.latency_seconds >= 0.0

    # zero_shot mode with failing llm.invoke
    zero_resp = agent_failing_llm.ask("Tips pemasaran UMKM", mode="zero_shot")
    assert isinstance(zero_resp, AgentChatResponse)
    assert zero_resp.mode == "zero_shot"
    assert zero_resp.error is not None and "429 RESOURCE_EXHAUSTED" in zero_resp.error
    assert zero_resp.retrieved_chunks == []
    assert zero_resp.tool_traces == []
    assert zero_resp.latency_seconds >= 0.0

    # analyze_profit with failing llm.invoke
    calc = calculate_marketplace_profit(
        MarketplaceProfitInput(
            product_name="Kopi Arabika",
            hpp_per_unit=20_000,
            selling_price=45_000,
        )
    )
    fin_resp = agent_failing_llm.analyze_profit(calc)
    assert isinstance(fin_resp, AgentChatResponse)
    assert fin_resp.mode == "financial_analysis"
    assert fin_resp.error is not None and "429 RESOURCE_EXHAUSTED" in fin_resp.error
    assert "kendala" in fin_resp.answer.lower()
    assert fin_resp.latency_seconds >= 0.0

    # Empty-message exception (e.g. RuntimeError("")) still populates non-empty response.error
    silent_err_agent = LabaGuardAgent(retriever=retriever, llm=FailingLLM(RuntimeError("")))
    silent_resp = silent_err_agent.ask("Uji error kosong", mode="zero_shot")
    assert silent_resp.error == "RuntimeError"

    # rag_only when retriever returns empty list uses informative placeholder in prompt
    class EmptyRetriever:
        def retrieve(self, query: str, top_k: int = 3):
            return []

    capture_llm = StubLLM(reply="Tidak ada data spesifik ditemukan.")
    empty_rag_agent = LabaGuardAgent(retriever=EmptyRetriever(), llm=capture_llm)  # type: ignore[arg-type]
    empty_rag_resp = empty_rag_agent.ask("Kueri tanpa kecocokan", mode="rag_only")
    assert empty_rag_resp.retrieved_chunks == []
    assert empty_rag_resp.citations == []
    assert "Tidak ditemukan potongan dokumen relevan." in capture_llm.calls[-1][-1].content

    # Partial progress in agent_tools (tool succeeds on turn 1, LLM fails on turn 2)
    class ToolThenFailChatModel(BaseChatModel):
        turn: int = 0

        @property
        def _llm_type(self) -> str:
            return "tool-then-fail"

        def bind_tools(self, tools: Any, **kwargs: Any) -> "ToolThenFailChatModel":
            return self

        def _generate(
            self,
            messages: List[BaseMessage],
            stop: Optional[List[str]] = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            self.turn += 1
            if self.turn == 1:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "search_umkm_regulations",
                                        "args": {"query": "PP 20 Tahun 2026"},
                                        "id": "call_fail_after_tool",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        )
                    ]
                )
            raise RuntimeError("503 Service Unavailable on follow-up turn")

    partial_agent = LabaGuardAgent(retriever=retriever, llm=ToolThenFailChatModel())
    partial_resp = partial_agent.ask("Aturan pajak PP 20/2026?", mode="agent_tools")
    assert partial_resp.error == "503 Service Unavailable on follow-up turn"
    assert len(partial_resp.tool_traces) == 1
    assert partial_resp.tool_traces[0].tool_name == "search_umkm_regulations"
    assert len(partial_resp.retrieved_chunks) == 3
    assert len(partial_resp.citations) > 0

    # URL extraction strips trailing punctuation
    assert agent_module._extract_urls("Lihat https://pajak.go.id/info.,; dan https://oss.go.id!") == [
        "https://pajak.go.id/info",
        "https://oss.go.id",
    ]


def test_web_search_preserves_full_urls_past_600_chars_in_citations():
    retriever = _make_local_retriever()
    # Position url2 so it straddles character 600 of the formatted output
    filler_to_cross_600 = "A" * 515
    url1 = "https://pajak.go.id/artikel-satu-panjang-sekali"
    url2 = "https://oss.go.id/panduan-nib-terbaru-2026-yang-melintasi-batas-preview-600-karakter"
    url3 = "https://halal.go.id/program-sehati-gratis-umkm"
    ddgs_rows = [
        {"title": "Hasil 1", "href": url1, "body": filler_to_cross_600},
        {"title": "Hasil 2", "href": url2, "body": "Ringkasan OSS RBA."},
        {"title": "Hasil 3", "href": url3, "body": "Ringkasan SEHATI."},
    ]

    web_tool_llm = ToolCallingStubChatModel(
        tool_name="web_search",
        tool_args={"query": "regulasi UMKM 2026"},
        final_text="Ringkasan hasil pencarian web.",
    )
    agent = LabaGuardAgent(
        retriever=retriever,
        llm=web_tool_llm,
        web_search_fn=lambda q: ddgs_rows,
    )
    resp = agent.ask("Cari info web regulasi UMKM 2026", mode="agent_tools")
    assert resp.error is None
    assert url1 in resp.citations
    assert url2 in resp.citations
    assert url3 in resp.citations
    assert all(c.startswith("https://") for c in resp.citations)
    # Ensure no partial/truncated URL fragments leaked from preview
    assert all(not c.endswith("...") for c in resp.citations)

    # Also verify empty iterator from DDGS/web_search_fn returns SEARCH_FAILED
    assert "SEARCH_FAILED" in agent_module._format_ddgs_results(iter([]))


def test_stale_chat_history_not_leaked_when_current_turn_aimessage_empty():
    retriever = _make_local_retriever()

    class EmptyCurrentTurnExecutor:
        def invoke(self, payload: Any, **kwargs: Any) -> dict:
            # Echo history messages plus empty AI reply for current turn
            return {
                "messages": [
                    *payload["messages"],
                    AIMessage(content=""),
                ]
            }

    agent = LabaGuardAgent(
        retriever=retriever,
        agent_executor=EmptyCurrentTurnExecutor(),
    )
    history = [
        {"role": "user", "content": "Pertanyaan sebelumnya"},
        {"role": "assistant", "content": "Jawaban lama yang tidak boleh bocor"},
    ]
    resp = agent.ask("Pertanyaan baru", chat_history=history, mode="agent_tools")
    assert resp.answer == "Maaf, agent tidak menghasilkan jawaban."
    assert "Jawaban lama yang tidak boleh bocor" not in resp.answer


def test_open_url_rejects_non_http_schemes_without_calling_requests_get(
    monkeypatch: pytest.MonkeyPatch,
):
    retriever = _make_local_retriever()
    trace_log: List[ToolTrace] = []
    called_urls: List[str] = []

    def guarded_requests_get(url: str, *args: Any, **kwargs: Any):
        called_urls.append(url)
        raise AssertionError(f"requests.get should not be called for URL: {url}")

    monkeypatch.setattr(agent_module.requests, "get", guarded_requests_get)

    tools = build_umkm_tools(retriever=retriever, trace_log=trace_log)
    tool_map = {t.name: t for t in tools}

    for bad_url in ("file:///etc/passwd", "ftp://example.com/data.txt", "javascript:alert(1)"):
        out = tool_map["open_url"].invoke({"url": bad_url})
        assert out.startswith("OPEN_URL_FAILED")
        assert "http atau https" in out

    assert called_urls == []


def test_groq_provider_missing_key_reports_groq_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    retriever = _make_local_retriever()
    agent = LabaGuardAgent(retriever=retriever, provider="groq")
    assert agent.provider == "groq"
    assert agent.model_name == "openai/gpt-oss-120b"

    resp = agent.ask("Bagaimana cara menghitung HPP?", mode="zero_shot")
    assert resp.error is not None
    assert "GROQ_API_KEY" in resp.error
    assert "GROQ_API_KEY" in resp.answer


def test_invalid_provider_raises_value_error():
    retriever = _make_local_retriever()
    with pytest.raises(ValueError, match="Provider tidak didukung"):
        LabaGuardAgent(retriever=retriever, provider="unknown")  # type: ignore[arg-type]


def test_groq_provider_instantiates_chat_groq(monkeypatch: pytest.MonkeyPatch):
    import langchain_groq

    captured: dict = {}

    class DummyChatGroq:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr(langchain_groq, "ChatGroq", DummyChatGroq)
    retriever = _make_local_retriever()
    agent = LabaGuardAgent(
        retriever=retriever,
        provider="groq",
        api_key="gsk-offline-dummy",
        model_name="meta-llama/llama-3.3-70b-versatile",
    )
    assert isinstance(agent.llm, DummyChatGroq)
    assert captured["model"] == "meta-llama/llama-3.3-70b-versatile"
    assert captured["api_key"] == "gsk-offline-dummy"
    assert captured["temperature"] == 0.1


def test_gemini_35_flash_lite_model_accepted():
    assert "models/gemini-3.5-flash-lite" in agent_module.PROVIDER_MODELS["gemini"]
    retriever = _make_local_retriever()
    agent = LabaGuardAgent(
        retriever=retriever,
        api_key="dummy-offline-test-key",
        model_name="models/gemini-3.5-flash-lite",
    )
    assert agent.model_name == "models/gemini-3.5-flash-lite"


def test_web_search_uses_serpapi_then_falls_back_to_ddgs(monkeypatch: pytest.MonkeyPatch):
    retriever = _make_local_retriever()
    trace_log: List[ToolTrace] = []
    url_store: List[str] = []

    class FallbackDDGS:
        def text(self, query: str, max_results: int = 5):
            return [
                {
                    "title": "DuckDuckGo Fallback",
                    "href": "https://ddg.example/pajak-umkm",
                    "body": "Hasil cadangan DuckDuckGo.",
                }
            ]

    monkeypatch.setattr(agent_module, "DDGS", FallbackDDGS)

    tools_ok = build_umkm_tools(
        retriever=retriever,
        trace_log=trace_log,
        url_store=url_store,
        serpapi_search_fn=lambda q: {
            "organic_results": [
                {
                    "title": "DJP PMK 37 2025",
                    "link": "https://pajak.go.id/berita/pmk37",
                    "snippet": "Aturan resmi PPh 22 marketplace.",
                }
            ]
        },
    )
    out_ok = {t.name: t for t in tools_ok}["web_search"].invoke({"query": "PMK 37 2025"})
    assert "DJP PMK 37 2025" in out_ok
    assert "https://pajak.go.id/berita/pmk37" in url_store

    def failing_serp(q: str) -> dict:
        raise RuntimeError("SerpAPI network failure")

    tools_fb = build_umkm_tools(
        retriever=retriever,
        trace_log=trace_log,
        url_store=url_store,
        serpapi_search_fn=failing_serp,
    )
    out_fb = {t.name: t for t in tools_fb}["web_search"].invoke({"query": "PMK 37 2025"})
    assert "DuckDuckGo Fallback" in out_fb
    assert "https://ddg.example/pajak-umkm" in url_store


def test_google_search_serpapi_handles_missing_key_or_package(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    res_no_key = agent_module.google_search_serpapi("umkm pajak")
    assert res_no_key.startswith("SEARCH_FAILED:")
    assert "SERPAPI_API_KEY" in res_no_key

    res_missing_pkg = agent_module.google_search_serpapi("umkm pajak", api_key="serp-test-key")
    assert res_missing_pkg.startswith("SEARCH_FAILED:")


def test_auto_mode_greeting_skips_retrieval_and_tools():
    retriever = _make_local_retriever()
    stub_llm = StubLLM(reply="Halo! Saya siap membantu menghitung margin marketplace dan cek aturan UMKM Anda.")
    agent = LabaGuardAgent(retriever=retriever, llm=stub_llm)

    resp = agent.ask("Halo, kamu bisa bantu apa?", mode="auto")
    assert resp.mode == "auto"
    assert resp.error is None
    assert "margin marketplace" in resp.answer
    assert resp.retrieved_chunks == []
    assert resp.tool_traces == []
    assert resp.citations == []
    assert len(stub_llm.calls) == 1


def test_auto_mode_pregrounds_regulations_and_supports_tool_calling():
    retriever = _make_local_retriever()
    calc_llm = ToolCallingStubChatModel(
        tool_name="calculate_umkm_profit",
        tool_args={
            "product_name": "Sambal Roa",
            "hpp_per_unit": 18000,
            "selling_price": 40000,
            "admin_pct": 8.0,
            "promo_pct": 4.5,
            "fixed_fee_per_order": 1250,
            "apply_pph22_05_pct": True,
        },
        final_text="Laba bersih Anda Rp15.550 per unit dengan ketentuan PMK 37/2025.",
    )
    agent = LabaGuardAgent(retriever=retriever, llm=calc_llm)

    resp = agent.ask(
        "Hitung profit Sambal Roa HPP 18000 harga jual 40000 admin 8% promo 4.5% fixed 1250 dan PPh 22 PMK 37/2025.",
        mode="auto",
    )
    assert resp.mode == "auto"
    assert resp.error is None
    assert "Rp15.550" in resp.answer
    assert len(resp.retrieved_chunks) >= 1
    assert any(t.tool_name == "calculate_umkm_profit" for t in resp.tool_traces)
    assert len(resp.citations) >= 1

    # Also verify pre-grounded prompt reaches executor cleanly
    stub_exec = StubAgentExecutor(content="PPh Pasal 22 marketplace sebesar 0,5%.")
    exec_agent = LabaGuardAgent(retriever=retriever, llm=StubLLM(), agent_executor=stub_exec)
    reg_resp = exec_agent.ask("Jelaskan aturan PPh 22 PMK 37/2025 untuk omzet di bawah Rp500 juta.", mode="auto")
    assert reg_resp.mode == "auto"
    sent_text = stub_exec.payloads[0]["messages"][-1].content
    assert "KONTEKS REFERENSI RESMI & DOKUMEN TOKO:" in sent_text
    assert "04_pajak_umkm_pp20_2026_pmk37_2025.md" in " ".join(reg_resp.citations)


def test_auto_mode_missing_key_returns_safe_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    retriever = _make_local_retriever()
    agent = LabaGuardAgent(retriever=retriever, api_key=None)
    resp = agent.ask("Bagaimana cara daftar NIB OSS?", mode="auto")
    assert resp.mode == "auto"
    assert resp.error is not None
    assert "GEMINI_API_KEY" in resp.error
