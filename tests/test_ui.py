"""End-to-end Streamlit UI integration tests via AppTest across all 8 pages."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from config.settings import BASE_DIR


def test_dashboard_themes_empty_states_and_all_pages() -> None:
    at = AppTest.from_file(str(BASE_DIR / "app" / "dashboard.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Overview failed: {at.exception}"
    assert at.session_state["app_theme"] == "dark"

    # Toggle Dark -> Light and verify persistence across navigation
    at.button(key="theme_toggle_overview").click().run()
    assert not at.exception
    assert at.session_state["app_theme"] == "light"

    # Empty state toggle & restore on Overview
    at.button(key="overview_clear_btn").click().run()
    assert not at.exception and at.session_state["dataset_mode"] == "empty"
    at.button(key="overview_restore_btn").click().run()
    assert not at.exception and at.session_state["dataset_mode"] == "cleaned"

    # Page 2: Upload Dataset
    at.switch_page("pages/01_Upload_Dataset.py").run()
    assert not at.exception and at.session_state["app_theme"] == "light"

    # Page 3: Sentiment Analysis + live single-review prediction
    at.switch_page("pages/02_Sentiment_Analysis.py").run()
    assert not at.exception
    at.text_area(key="live_sentiment_input").set_value("Very bad product, not working at all.").run()
    at.button(key="live_sentiment_btn").click().run()
    assert not at.exception
    md_text = "\n".join(m.value for m in at.markdown)
    assert "Negative" in md_text

    # Page 4: Topic Discovery
    at.switch_page("pages/03_Topic_Discovery.py").run()
    assert not at.exception

    # Page 5: Keyword Analysis + search filter
    at.switch_page("pages/04_Keyword_Analysis.py").run()
    assert not at.exception
    at.text_input(key="kw_search").set_value("quality").run()
    assert not at.exception

    # Page 6: Business Insights (non-LLM statistical view + on-demand check)
    at.switch_page("pages/05_Business_Insights.py").run()
    assert not at.exception

    # Page 7: Model Performance (real test-set metrics)
    at.switch_page("pages/06_Model_Performance.py").run()
    assert not at.exception
    perf_md = "\n".join(m.value for m in at.markdown)
    assert "93.72%" in perf_md or "Model Evaluation Report" in perf_md

    # Page 8: About Project
    at.switch_page("pages/07_About_Project.py").run()
    assert not at.exception and at.session_state["app_theme"] == "light"
