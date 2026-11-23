from pathlib import Path
from typing import Any, Dict

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

import src.evaluator as evaluator_module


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


def test_tab2_simulator_calculation_and_invalid_deduction_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
    assert not at.exception

    tab2 = at.tabs[1]
    assert len(tab2.selectbox) >= 1
    tab2_text = _collect_tab_text(tab2)
    assert "PROFIT_AMAN" in tab2_text
    assert "Harga Minimal Anti-Rugi" in tab2_text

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


def test_tab3_honest_empty_state_and_loaded_results_rendering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_offline_test_env(monkeypatch)

    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
    assert not at.exception

    tab3_text = _collect_tab_text(at.tabs[2])
    assert "python scripts/run_evaluation.py" in tab3_text
    assert "python scripts/generate_poster_charts.py" in tab3_text
    assert "Baseline Zero-Shot LLM" in tab3_text
    assert "LabaGuard Agentic" in tab3_text

    # Also verify rendering when real-shaped evaluation results dict is returned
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
        "records": [],
    }
    monkeypatch.setattr(evaluator_module, "load_evaluation_results", lambda *a, **kw: sample_eval)
    at_loaded = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25).run()
    assert not at_loaded.exception
    assert len(at_loaded.tabs[2].dataframe) >= 1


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

    # Valid PDF bytes are ingested cleanly and show st.success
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


def test_requirements_and_zero_em_dash_compliance() -> None:
    app_src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    req_src = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8")
    test_src = Path(__file__).read_text(encoding="utf-8")

    assert "\u2014" not in app_src
    assert "\u2014" not in req_src
    assert "\u2014" not in test_src
    assert "SAPA-UMKM" not in app_src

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
