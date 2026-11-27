from pathlib import Path
import tempfile
from typing import Any

from langchain_core.embeddings import FakeEmbeddings
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

import src.agent as agent_module
import src.rag_engine as rag_module


ROOT_DIR = Path(__file__).resolve().parent.parent


def _collect_tab_text(tab_node: Any) -> str:
    parts = [getattr(m, "value", "") for m in tab_node.markdown]
    parts.extend(getattr(c, "value", "") for c in tab_node.caption)
    parts.extend(getattr(c, "value", "") for c in tab_node.code)
    parts.extend(getattr(i, "value", "") for i in tab_node.info)
    parts.extend(getattr(w, "value", "") for w in tab_node.warning)
    parts.extend(getattr(e, "value", "") for e in tab_node.error)
    return "\n".join(str(p) for p in parts)


def _find_number_input_by_label(tab_node: Any, label_fragment: str) -> Any:
    target = label_fragment.lower()
    for widget in tab_node.number_input:
        if target in str(getattr(widget, "label", "")).lower():
            return widget
    raise AssertionError(f"NumberInput containing '{label_fragment}' not found.")


def _set_offline_test_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LABAGUARD_SKIP_DOTENV", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)


def test_app_initial_load_renders_two_pure_user_tabs_and_clean_sidebar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()

    assert not at.exception
    assert len(at.tabs) == 2
    assert [t.label for t in at.tabs] == [
        "Konsultasi AI",
        "Simulator Harga & Anti-Rugi",
    ]

    # Pure end-user sidebar must expose zero model pickers, zero mode selectors, and zero API key inputs
    assert len(at.sidebar.selectbox) == 0
    assert len(at.sidebar.radio) == 0
    assert len(at.sidebar.text_input) == 0
    assert len(at.sidebar.file_uploader) == 1
    assert at.sidebar.button(key="reset_chat_btn") is not None

    sidebar_text = "\n".join(
        [str(getattr(m, "value", "")) for m in at.sidebar.markdown]
        + [str(getattr(c, "value", "")) for c in at.sidebar.caption]
    )
    assert "Cakupan Layanan" in sidebar_text
    assert "Dokumen Toko" in sidebar_text
    assert "TF-IDF" not in sidebar_text
    assert "FAISS" not in sidebar_text
    assert "GEMINI_API_KEY" not in sidebar_text

    tab1_text = _collect_tab_text(at.tabs[0])
    assert "Siap Membantu Bisnis UMKM Anda" in tab1_text
    assert "Agentic RAG" not in tab1_text
    assert "FAISS" not in tab1_text
    assert "TF-IDF" not in tab1_text

    # Empty-state chat container must render visually ABOVE st.chat_input
    tab1_children = list(at.tabs[0].children.values())
    assert type(tab1_children[-1]).__name__ == "ChatInput"


def test_tab2_simulator_calculation_and_invalid_deduction_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
    assert not at.exception

    tab2 = at.tabs[1]
    assert len(tab2.selectbox) >= 1
    assert len(tab2.dataframe) == 0
    tab2_text = _collect_tab_text(tab2)
    assert "PROFIT_AMAN" in tab2_text
    assert "Harga Minimal Anti-Rugi" in tab2_text
    assert '<div class="status-banner-main">Laba Bersih: <span class="mono-num">' in tab2_text
    assert '<table class="breakdown-table">' in tab2_text
    assert "Net Payout ke Penjual" in tab2_text
    assert "Laba Bersih per Unit" in tab2_text

    # Test switching channel preset updates fees cleanly
    tab2.selectbox[0].select("Langsung / WhatsApp")
    at = at.run()
    assert not at.exception
    assert _find_number_input_by_label(at.tabs[1], "Biaya Admin").value == 0.0

    # Test deduction >= 100% triggers clean st.error without crashing
    _find_number_input_by_label(at.tabs[1], "Biaya Admin").set_value(60.0)
    _find_number_input_by_label(at.tabs[1], "Promo").set_value(45.0)
    at = at.run()

    assert not at.exception
    tab2_after_err = at.tabs[1]
    assert len(tab2_after_err.error) >= 1
    err_text = "\n".join(str(e.value) for e in tab2_after_err.error)
    assert "100%" in err_text or "potongan" in err_text.lower()

    # Restore valid percentages and test RUGI state
    _find_number_input_by_label(tab2_after_err, "Biaya Admin").set_value(8.0)
    _find_number_input_by_label(tab2_after_err, "Promo").set_value(4.5)
    _find_number_input_by_label(tab2_after_err, "HPP").set_value(50000.0)
    _find_number_input_by_label(tab2_after_err, "Harga Jual").set_value(40000.0)
    at = at.run()

    assert not at.exception
    tab2_rugi_text = _collect_tab_text(at.tabs[1])
    assert "RUGI" in tab2_rugi_text

    # Test PMK 37/2025 omzet <= Rp500 juta exemption checkbox + AI analysis non-technical fallback
    at.tabs[1].checkbox[0].check()
    at.tabs[1].button[0].click()
    at = at.run()
    assert not at.exception
    tab2_exempt_text = _collect_tab_text(at.tabs[1])
    assert "PMK 37/2025" in tab2_exempt_text
    assert "tidak aktif sementara" in tab2_exempt_text
    assert "GEMINI_API_KEY" not in tab2_exempt_text


def test_tab1_quick_prompt_without_api_key_shows_friendly_user_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
    assert not at.exception

    tab1 = at.tabs[0]
    assert len(tab1.button) >= 4
    tab1.button[1].click()
    at = at.run()

    assert not at.exception
    tab1_after = at.tabs[0]
    after_text = _collect_tab_text(tab1_after)
    assert "Layanan konsultasi AI sedang tidak aktif sementara" in after_text
    assert "GEMINI_API_KEY" not in after_text
    assert len(tab1_after.expander) == 1
    assert "Panduan Pajak UMKM" in after_text
    assert type(list(tab1_after.children.values())[-1]).__name__ == "ChatInput"


def test_tab1_keyed_agent_uses_auto_mode_and_hides_technical_traces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_idx = Path(tmp_dir) / "faiss_idx"
        orig_retriever_cls = rag_module.HybridRAGRetriever
        captured_ask_kwargs: dict = {}

        class IsolatedRetriever(orig_retriever_cls):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["index_dir"] = tmp_idx
                kwargs["embedding_model"] = FakeEmbeddings(size=16)
                super().__init__(*args, **kwargs)

        class StubAgent:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                captured_ask_kwargs["init_model"] = kwargs.get("model_name")
                captured_ask_kwargs["init_provider"] = kwargs.get("provider")

            def ask(self, question: str, **kwargs: Any) -> agent_module.AgentChatResponse:
                captured_ask_kwargs["mode"] = kwargs.get("mode")
                return agent_module.AgentChatResponse(
                    answer="PPh Pasal 22 marketplace sebesar 0,5% diatur dalam PMK Nomor 37 Tahun 2025.",
                    mode="auto",
                    retrieved_chunks=[
                        rag_module.RagChunk(
                            chunk_id="chunk_001",
                            source_file="04_pajak_umkm_pp20_2026_pmk37_2025.md",
                            section_title="PMK Nomor 37 Tahun 2025",
                            content="Pemungutan PPh Pasal 22 sebesar 0,5% atas peredaran bruto.",
                            score=0.92,
                            backend="faiss",
                        )
                    ],
                    tool_traces=[
                        agent_module.ToolTrace(
                            tool_name="search_umkm_regulations",
                            args={"query": question},
                            output_preview="Ditemukan PMK Nomor 37 Tahun 2025.",
                        )
                    ],
                    citations=[
                        "04_pajak_umkm_pp20_2026_pmk37_2025.md (PMK Nomor 37 Tahun 2025)",
                        "https://peraturan.bpk.go.id/Details/322300/pmk-no-37-tahun-2025",
                    ],
                    latency_seconds=0.35,
                )

        monkeypatch.setattr(rag_module, "HybridRAGRetriever", IsolatedRetriever)
        monkeypatch.setattr(agent_module, "LabaGuardAgent", StubAgent)
        monkeypatch.setenv("GEMINI_API_KEY", "test-key-offline-stub")

        at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
        assert not at.exception

        at.tabs[0].chat_input[0].set_value("Bagaimana aturan PPh 22 marketplace?")
        at = at.run()

        assert not at.exception
        assert captured_ask_kwargs["init_provider"] == "gemini"
        assert captured_ask_kwargs["init_model"] == "gemini-3.5-flash"
        assert captured_ask_kwargs["mode"] == "auto"

        tab1 = at.tabs[0]
        assert len(tab1.chat_message) == 2
        assert type(list(tab1.children.values())[-1]).__name__ == "ChatInput"
        tab1_text = _collect_tab_text(tab1)
        assert "Panduan Pajak UMKM (PP 20/2026 &amp; PMK 37/2025)" in tab1_text
        assert "https://peraturan.bpk.go.id/Details/322300/pmk-no-37-tahun-2025" in tab1_text
        # Only Sumber Rujukan expander rendered; technical tool trace JSON & Mode footer are hidden
        assert len(tab1.expander) == 1
        assert "Jejak Tool" not in tab1_text
        assert "Mode:" not in tab1_text

        # Reset conversation clears chat history back to empty state
        at.sidebar.button(key="reset_chat_btn").click()
        at = at.run()
        assert not at.exception
        assert len(at.tabs[0].chat_message) == 0
        assert "Siap Membantu Bisnis UMKM Anda" in _collect_tab_text(at.tabs[0])


def test_sidebar_pdf_upload_valid_and_corrupt_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
    assert not at.exception
    assert len(at.sidebar.file_uploader) == 1

    # Corrupt PDF bytes trigger clean st.error
    at.sidebar.file_uploader[0].upload("rusak.pdf", b"bukan file pdf", "application/pdf")
    at = at.run()
    assert not at.exception
    assert len(at.sidebar.error) >= 1
    assert "rusak.pdf" in at.sidebar.error[0].value

    # Valid PDF bytes are ingested cleanly and show friendly user confirmation
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Ketentuan tambahan promo UMKM 2026: batas voucher maksimal 10 persen.")
    pdf_bytes = doc.tobytes()
    doc.close()

    at.sidebar.file_uploader[0].upload("aturan_promo.pdf", pdf_bytes, "application/pdf")
    at = at.run()
    assert not at.exception
    assert len(at.sidebar.success) >= 1
    assert "aturan_promo.pdf" in at.sidebar.success[0].value
    assert "siap dirujuk dalam konsultasi" in at.sidebar.success[0].value


def test_main_reuses_session_retriever_from_env_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app as app_module

    lookup_calls: list[str] = []

    class DummyTabCtx:
        def __enter__(self) -> "DummyTabCtx":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    fake_session_state: dict = {}
    monkeypatch.setenv("LABAGUARD_SKIP_DOTENV", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "env-fixed-key")
    monkeypatch.setattr(app_module.st, "session_state", fake_session_state)
    monkeypatch.setattr(app_module.st, "set_page_config", lambda **kw: None)
    monkeypatch.setattr(app_module.st, "markdown", lambda *a, **kw: None)
    monkeypatch.setattr(
        app_module.st,
        "tabs",
        lambda labels: [DummyTabCtx(), DummyTabCtx()],
    )
    monkeypatch.setattr(app_module, "load_env_file", lambda *a, **kw: None)
    monkeypatch.setattr(app_module, "_init_session_state", lambda: None)
    monkeypatch.setattr(app_module, "_render_styles", lambda: None)
    monkeypatch.setattr(
        app_module,
        "_get_session_retriever",
        lambda key: lookup_calls.append(key) or object(),
    )
    monkeypatch.setattr(app_module, "_render_sidebar", lambda r: None)
    monkeypatch.setattr(app_module, "_render_chat_tab", lambda *a, **kw: None)
    monkeypatch.setattr(app_module, "_render_simulator_tab", lambda *a, **kw: None)

    app_module.main()
    assert lookup_calls == ["env-fixed-key"]


def test_waterfall_connectors_and_compliance_rules() -> None:
    import app as app_module
    from src.profit_engine import MarketplaceProfitInput, calculate_marketplace_profit

    res = calculate_marketplace_profit(
        MarketplaceProfitInput(
            product_name="Sambal Roa",
            hpp_per_unit=18000,
            selling_price=40000,
            admin_pct=8.0,
            promo_pct=4.5,
            fixed_fee_per_order=1250,
            apply_pph22_05_pct=True,
        )
    )
    fig = app_module.build_waterfall_figure(res, seller_voucher_rupiah=0.0)
    try:
        ax = fig.axes[0]
        assert len(ax.lines) == 5
    finally:
        import matplotlib.pyplot as plt

        plt.close(fig)

    app_src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    req_src = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")
    test_src = Path(__file__).read_text(encoding="utf-8")
    theme_cfg_path = ROOT_DIR / ".streamlit" / "config.toml"
    assert theme_cfg_path.exists(), "Missing .streamlit/config.toml forcing light theme"
    theme_cfg = theme_cfg_path.read_text(encoding="utf-8")

    assert "\u2014" not in app_src
    assert "\u2014" not in req_src
    assert "\u2014" not in test_src
    assert "\u2014" not in theme_cfg
    assert "SAPA-UMKM" not in app_src
    assert 'base = "light"' in theme_cfg
    assert 'primaryColor = "#0F5132"' in theme_cfg
    assert 'backgroundColor = "#FBF9F5"' in theme_cfg
    assert 'secondaryBackgroundColor = "#FFFFFF"' in theme_cfg
    assert 'textColor = "#14221F"' in theme_cfg

    expected_packages = [
        "google-genai",
        "langchain",
        "langchain-core",
        "langchain-community",
        "langchain-google-genai",
        "langchain-groq",
        "langchain-text-splitters",
        "faiss-cpu",
        "PyMuPDF",
        "ddgs",
        "trafilatura",
        "streamlit",
        "pandas",
        "matplotlib",
        "pytest",
    ]
    req_lower = req_src.lower()
    for pkg in expected_packages:
        assert pkg.lower() in req_lower, f"Missing package in requirements.txt: {pkg}"
