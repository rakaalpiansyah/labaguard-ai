import json
from pathlib import Path
import tempfile
from typing import Any, Dict

from langchain_core.embeddings import FakeEmbeddings
import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from scripts.generate_poster_charts import generate_charts
import src.agent as agent_module
import src.evaluator as evaluator_module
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
    monkeypatch.setattr(evaluator_module, "load_evaluation_results", lambda *a, **kw: None)


def test_app_initial_load_renders_three_tabs_and_sidebar_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()

    assert not at.exception
    assert len(at.tabs) == 3
    assert [t.label for t in at.tabs] == [
        "Asisten Chat Agent",
        "Simulator Harga & Anti-Rugi",
        "Lab Evaluasi & Bukti Ilmiah",
    ]

    sidebar_text = "\n".join(
        [str(getattr(m, "value", "")) for m in at.sidebar.markdown]
        + [str(getattr(c, "value", "")) for c in at.sidebar.caption]
        + [str(getattr(i, "value", "")) for i in at.sidebar.info]
        + [str(getattr(w, "value", "")) for w in at.sidebar.warning]
    )
    assert "TF-IDF Fallback" in sidebar_text or "tfidf_fallback" in sidebar_text.lower()

    assert len(at.sidebar.radio) >= 1
    mode_options = list(at.sidebar.radio[0].options)
    assert "Agentic RAG + Tools" in mode_options
    assert "FAISS Vector RAG" in mode_options
    assert "Zero-Shot LLM" in mode_options

    tab1_text = _collect_tab_text(at.tabs[0])
    assert "LabaGuard UMKM" in tab1_text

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

    # Test PMK 37/2025 omzet <= Rp500 juta exemption checkbox + AI analysis button fallback without API key
    at.tabs[1].checkbox[0].check()
    at.tabs[1].button[0].click()
    at = at.run()
    assert not at.exception
    tab2_exempt_text = _collect_tab_text(at.tabs[1])
    assert "PMK 37/2025" in tab2_exempt_text
    assert "GEMINI_API_KEY" in tab2_exempt_text


def test_tab3_honest_empty_state_and_loaded_results_with_charts_and_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_load_eval = evaluator_module.load_evaluation_results
    _set_offline_test_env(monkeypatch)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        monkeypatch.setenv("LABAGUARD_RESULTS_DIR", str(tmp_path))

        # 1. Absent eval_results.json shows honest empty state
        at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
        assert not at.exception
        tab3_text = _collect_tab_text(at.tabs[2])
        assert "python scripts/run_evaluation.py" in tab3_text
        assert "python scripts/generate_poster_charts.py" in tab3_text
        assert "Baseline Zero-Shot LLM" in tab3_text
        assert "LabaGuard Agentic" in tab3_text

        # 2. Empty summary_by_mode dict {} also guards into honest empty state
        monkeypatch.setattr(
            evaluator_module,
            "load_evaluation_results",
            lambda *a, **kw: {"evaluated_samples": 0, "summary_by_mode": {}},
        )
        at_empty_dict = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
        assert not at_empty_dict.exception
        assert "Hasil Evaluasi Live Belum Tersedia" in _collect_tab_text(at_empty_dict.tabs[2])

        # 3. Loaded results with non-empty records (including missing latency) and PNG charts
        sample_eval: Dict[str, Any] = {
            "evaluated_samples": 30,
            "metadata": {
                "model_name": "gemini-3.1-flash-lite",
                "dataset_path": "data/eval_dataset_v2.json",
                "retriever_backend": "faiss",
                "generated_at_utc": "2026-11-23T15:00:00+00:00",
            },
            "summary_by_mode": {
                "zero_shot": {
                    "avg_fact_coverage": 0.45,
                    "fact_coverage_regulasi_2025_2026": 0.30,
                    "fact_coverage_legalitas": 0.60,
                    "numerical_accuracy_pct": 20.0,
                    "citation_rate_pct": 10.0,
                    "avg_latency_seconds": 1.1,
                    "overall_score_pct": 36.67,
                },
                "rag_only": {
                    "avg_fact_coverage": 0.80,
                    "fact_coverage_regulasi_2025_2026": 0.78,
                    "fact_coverage_legalitas": 0.82,
                    "numerical_accuracy_pct": 30.0,
                    "citation_rate_pct": 95.0,
                    "avg_latency_seconds": 1.4,
                    "overall_score_pct": 63.33,
                },
                "agent_tools": {
                    "avg_fact_coverage": 0.90,
                    "fact_coverage_regulasi_2025_2026": 0.88,
                    "fact_coverage_legalitas": 0.92,
                    "numerical_accuracy_pct": 100.0,
                    "citation_rate_pct": 100.0,
                    "avg_latency_seconds": 2.9,
                    "overall_score_pct": 93.33,
                },
            },
            "retrieval_comparison": {
                "tfidf": {"total_questions": 20, "hits": 18, "recall_at_3_pct": 90.0},
                "faiss": {"total_questions": 20, "hits": 20, "recall_at_3_pct": 100.0},
            },
            "records": [
                {
                    "id": "Q01",
                    "category": "REGULASI_2025_2026",
                    "question": "Bagaimana aturan PPh 22 marketplace pada PMK 37/2025?",
                    "expected_source": "04_pajak_umkm_pp20_2026_pmk37_2025.md",
                    "modes": {"agent_tools": {"latency_seconds": 2.15}},
                },
                {
                    "id": "Q02",
                    "category": "LEGALITAS_UMKM",
                    "question": "Apa syarat NIB OSS RBA mikro?",
                    "expected_source": "01_panduan_nib_oss.md",
                    "modes": {},
                },
            ],
        }
        eval_json_path = tmp_path / "eval_results.json"
        eval_json_path.write_text(json.dumps(sample_eval), encoding="utf-8")
        monkeypatch.setattr(evaluator_module, "load_evaluation_results", real_load_eval)
        generate_charts(results_path=eval_json_path, output_dir=tmp_path)

        at_loaded = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
        assert not at_loaded.exception
        tab3_loaded = at_loaded.tabs[2]
        assert len(tab3_loaded.dataframe) >= 3
        assert len(tab3_loaded.expander) >= 1
        assert len(tab3_loaded.image) == 2


def test_tab1_quick_prompt_without_api_key_shows_friendly_fallback(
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
    assert "GEMINI_API_KEY" in after_text
    assert len(tab1_after.expander) >= 1 or "04_pajak_umkm_pp20_2026_pmk37_2025.md" in after_text
    # Chat messages remain visually above ChatInput
    assert type(list(tab1_after.children.values())[-1]).__name__ == "ChatInput"


def test_tab1_keyed_agent_shows_traces_citations_and_resets_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_idx = Path(tmp_dir) / "faiss_idx"
        orig_retriever_cls = rag_module.HybridRAGRetriever

        class IsolatedRetriever(orig_retriever_cls):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["index_dir"] = tmp_idx
                kwargs["embedding_model"] = FakeEmbeddings(size=16)
                super().__init__(*args, **kwargs)

        class StubAgent:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def ask(self, question: str, **kwargs: Any) -> agent_module.AgentChatResponse:
                return agent_module.AgentChatResponse(
                    answer="PPh Pasal 22 marketplace sebesar 0,5% diatur dalam PMK Nomor 37 Tahun 2025.",
                    mode=str(kwargs.get("mode", "agent_tools")),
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
                        "https://pajak.go.id/pmk-37-2025",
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
        tab1 = at.tabs[0]
        assert len(tab1.chat_message) == 2
        assert type(list(tab1.children.values())[-1]).__name__ == "ChatInput"
        tab1_text = _collect_tab_text(tab1)
        assert "PMK Nomor 37 Tahun 2025" in tab1_text
        assert "search_umkm_regulations" in tab1_text
        assert "https://pajak.go.id/pmk-37-2025" in tab1_text
        assert len(tab1.expander) == 2

        # Reset conversation clears chat history back to empty state
        at.sidebar.button(key="reset_chat_btn").click()
        at = at.run()
        assert not at.exception
        assert len(at.tabs[0].chat_message) == 0
        assert "Siap Memulai Konsultasi LabaGuard UMKM" in _collect_tab_text(at.tabs[0])


def test_sidebar_pdf_upload_valid_and_corrupt_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re

    _set_offline_test_env(monkeypatch)

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
    assert not at.exception
    assert len(at.sidebar.file_uploader) == 1

    def _extract_sidebar_status_boxes(app_test: AppTest) -> list[str]:
        return [
            str(getattr(m, "value", ""))
            for m in app_test.sidebar.markdown
            if "Backend Aktif:" in str(getattr(m, "value", ""))
        ]

    initial_boxes = _extract_sidebar_status_boxes(at)
    assert len(initial_boxes) == 1
    initial_match = re.search(r'<span class="mono-num">(\d+)</span> bagian', initial_boxes[0])
    assert initial_match is not None
    initial_doc_count = int(initial_match.group(1))

    # Corrupt PDF bytes trigger clean st.error
    at.sidebar.file_uploader[0].upload("rusak.pdf", b"bukan file pdf", "application/pdf")
    at = at.run()
    assert not at.exception
    assert len(at.sidebar.error) >= 1
    assert "rusak.pdf" in at.sidebar.error[0].value

    # Valid PDF bytes are ingested cleanly, show st.success, and update sidebar status immediately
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

    updated_boxes = _extract_sidebar_status_boxes(at)
    assert len(updated_boxes) == 1
    updated_match = re.search(r'<span class="mono-num">(\d+)</span> bagian', updated_boxes[0])
    assert updated_match is not None
    updated_doc_count = int(updated_match.group(1))
    assert updated_doc_count > initial_doc_count


def test_tab3_escapes_evaluated_samples_and_css_highlights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)
    xss_payload = '<script>alert("xss")</script>'
    monkeypatch.setattr(
        evaluator_module,
        "load_evaluation_results",
        lambda *a, **kw: {
            "evaluated_samples": xss_payload,
            "metadata": {
                "model_name": "gemini-3.1-flash-lite",
                "retriever_backend": "faiss",
                "dataset_path": "data/eval_dataset_v2.json",
            },
            "summary_by_mode": {
                "zero_shot": {"overall_score_pct": 30.0},
                "rag_only": {"overall_score_pct": 60.0},
                "agent_tools": {"overall_score_pct": 90.0},
            },
        },
    )

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
    assert not at.exception
    tab3_text = _collect_tab_text(at.tabs[2])
    assert xss_payload not in tab3_text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in tab3_text

    app_src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    assert '[role="option"]:hover' in app_src
    assert '[role="option"][aria-selected="true"]' in app_src
    assert "#F2EFE9" in app_src
    assert "#ECFDF5" in app_src
    assert "clamp(1.05rem, 1.4vw, 1.3rem)" in app_src


def test_sidebar_status_reflects_mid_session_fallback_on_pdf_upload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re

    _set_offline_test_env(monkeypatch)

    class FlakyPdfEmbeddings(FakeEmbeddings):
        fail_on_add: bool = False

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            if self.fail_on_add:
                raise RuntimeError("429 Quota exceeded during PDF embed")
            return super().embed_documents(texts)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_idx = Path(tmp_dir) / "faiss_idx"
        orig_retriever_cls = rag_module.HybridRAGRetriever
        shared_emb = FlakyPdfEmbeddings(size=16)

        class MidSessionFallbackRetriever(orig_retriever_cls):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                kwargs["index_dir"] = tmp_idx
                kwargs["embedding_model"] = shared_emb
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(rag_module, "HybridRAGRetriever", MidSessionFallbackRetriever)
        monkeypatch.setenv("GEMINI_API_KEY", "test-key-mid-session-fallback")

        at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
        assert not at.exception

        initial_boxes = [
            str(getattr(m, "value", ""))
            for m in at.sidebar.markdown
            if "Backend Aktif:" in str(getattr(m, "value", ""))
        ]
        assert len(initial_boxes) == 1
        assert "FAISS Vector" in initial_boxes[0]
        m0 = re.search(r'<span class="mono-num">(\d+)</span> bagian', initial_boxes[0])
        assert m0 is not None
        initial_count = int(m0.group(1))

        # Trigger embedding failure on next PDF upload
        shared_emb.fail_on_add = True
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Aturan tambahan UMKM untuk uji fallback mid-session.")
        pdf_bytes = doc.tobytes()
        doc.close()

        at.sidebar.file_uploader[0].upload("uji_fallback.pdf", pdf_bytes, "application/pdf")
        at = at.run()
        assert not at.exception

        updated_boxes = [
            str(getattr(m, "value", ""))
            for m in at.sidebar.markdown
            if "Backend Aktif:" in str(getattr(m, "value", ""))
        ]
        assert len(updated_boxes) == 1
        assert "TF-IDF Fallback" in updated_boxes[0]
        assert "429 Quota exceeded during PDF embed" in updated_boxes[0]
        m1 = re.search(r'<span class="mono-num">(\d+)</span> bagian', updated_boxes[0])
        assert m1 is not None
        assert int(m1.group(1)) > initial_count


def test_main_skips_duplicate_retriever_lookup_when_key_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app as app_module

    lookup_calls: list[str] = []

    class DummyTabCtx:
        def __enter__(self) -> "DummyTabCtx":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    fake_session_state = {"gemini_api_key_input": "same-key"}
    monkeypatch.setattr(app_module.st, "session_state", fake_session_state)
    monkeypatch.setattr(app_module.st, "set_page_config", lambda **kw: None)
    monkeypatch.setattr(app_module.st, "markdown", lambda *a, **kw: None)
    monkeypatch.setattr(
        app_module.st,
        "tabs",
        lambda labels: [DummyTabCtx(), DummyTabCtx(), DummyTabCtx()],
    )
    monkeypatch.setattr(app_module, "load_env_file", lambda *a, **kw: None)
    monkeypatch.setattr(app_module, "_init_session_state", lambda: None)
    monkeypatch.setattr(app_module, "_render_styles", lambda: None)
    monkeypatch.setattr(
        app_module,
        "_get_session_retriever",
        lambda key: lookup_calls.append(key) or object(),
    )
    monkeypatch.setattr(
        app_module,
        "_render_sidebar",
        lambda r: {
            "provider": "gemini",
            "model_name": "gemini-3.1-flash-lite",
            "gemini_api_key": "same-key",
            "active_api_key": "same-key",
            "serpapi_key": "",
            "mode_code": "agent_tools",
        },
    )
    monkeypatch.setattr(app_module, "_render_chat_tab", lambda *a, **kw: None)
    monkeypatch.setattr(app_module, "_render_simulator_tab", lambda *a, **kw: None)
    monkeypatch.setattr(app_module, "_render_evaluation_tab", lambda: None)

    app_module.main()
    assert lookup_calls == ["same-key"]

    # When sidebar updates the key, main() refreshes retriever once more
    lookup_calls.clear()
    monkeypatch.setattr(
        app_module,
        "_render_sidebar",
        lambda r: {
            "provider": "gemini",
            "model_name": "gemini-3.1-flash-lite",
            "gemini_api_key": "updated-key",
            "active_api_key": "updated-key",
            "serpapi_key": "",
            "mode_code": "agent_tools",
        },
    )
    app_module.main()
    assert lookup_calls == ["same-key", "updated-key"]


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
        # 1 baseline axhline + 4 dotted connectors (including HPP -> Laba Bersih)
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


def test_sidebar_switches_provider_to_groq_and_updates_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
    assert not at.exception
    assert len(at.sidebar.selectbox) >= 2
    assert list(at.sidebar.selectbox[1].options) == [
        "gemini-3.1-flash-lite",
        "models/gemini-3.5-flash-lite",
    ]

    at.sidebar.selectbox[0].select("Groq (Open Models)")
    at = at.run()
    assert not at.exception
    assert list(at.sidebar.selectbox[1].options) == [
        "openai/gpt-oss-120b",
        "meta-llama/llama-3.3-70b-versatile",
        "meta-llama/llama-4-scout-17b-16e-instruct",
    ]
    assert at.sidebar.selectbox[1].value == "openai/gpt-oss-120b"
    assert any(
        "Groq API Key" in str(getattr(w, "label", "")) for w in at.sidebar.text_input
    )
    sidebar_warnings = "\n".join(str(getattr(w, "value", "")) for w in at.sidebar.warning)
    assert "GROQ_API_KEY" in sidebar_warnings
