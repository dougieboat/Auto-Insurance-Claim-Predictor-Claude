"""Smoke tests for the Streamlit app, run headless with streamlit.testing."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")
pytestmark = pytest.mark.skipif(not (ROOT / "model" / "claim_model.joblib").exists(), reason="model not trained yet")


def run_app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(APP, default_timeout=120).run()


def test_app_loads_without_errors():
    at = run_app()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Check a Customer", "Forecast a Portfolio", "Model Performance",
                                          "About and Glossary"]


def test_single_customer_estimate_shows_likelihood_tier_and_reasons():
    at = run_app()
    product = next(s for s in at.selectbox if s.label == "Insurance product")
    product.set_value("Muuve").run()
    next(b for b in at.button if b.label == "Estimate claim likelihood").click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Likelihood of a claim in the next 3 months" in labels
    assert any("Why this estimate" in m.value for m in at.markdown)


def test_lga_list_follows_the_state():
    at = run_app()
    next(s for s in at.selectbox if s.label == "State").set_value("Lagos State").run()
    lga = next(s for s in at.selectbox if s.label == "Local Government Area (LGA)")
    assert "Ikeja" in lga.options and "Ibadan North" not in lga.options


def test_custom_term_box_only_appears_when_needed():
    at = run_app()
    assert not any(n.label == "Custom term (days)" for n in at.number_input)
    next(s for s in at.selectbox if s.label == "Policy term").set_value("Custom").run()
    assert any(n.label == "Custom term (days)" for n in at.number_input)


def test_sample_batch_forecast():
    at = run_app()
    next(b for b in at.button if b.label.startswith("Or use the sample file")).click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Expected claims (next 3 months)" in labels
