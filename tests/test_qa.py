import os
from unittest.mock import patch, MagicMock
import pytest
import pandas as pd

from src.profiler import profile_dataframe, create_llm_metadata
from src.explainer import (
    explain_result,
    answer_dataset_question,
    UNMAPPABLE_FALLBACK
)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "region": ["North", "South", "North", "East", "West", "North", "South"],
        "sales": [100.0, 200.0, 150.0, 300.0, 250.0, 120.0, 180.0],
        "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"]
    })


def test_unmappable_plan_returns_exact_fallback():
    answer = explain_result(
        user_question="Predict future stock price",
        calculated_result=None
    )
    assert answer == UNMAPPABLE_FALLBACK


def test_failed_execution_returns_exact_fallback():
    failed_result = {"status": "error", "error": "Column not found"}
    answer = explain_result(
        user_question="Calculate average",
        calculated_result=failed_result
    )
    assert answer == UNMAPPABLE_FALLBACK


@patch("src.planner.get_gemini_client")
@patch("src.explainer.get_gemini_client")
def test_mocked_end_to_end_qa_pipeline(mock_exp_client, mock_plan_client, sample_df):
    # Mock Planner response
    mock_plan_resp = MagicMock()
    mock_plan_resp.text = '{"is_supported": true, "operation": "groupby_aggregate", "columns": ["region", "sales"], "parameters": {"agg_func": "mean"}}'
    mock_plan_inst = MagicMock()
    mock_plan_inst.models.generate_content.return_value = mock_plan_resp
    mock_plan_client.return_value = mock_plan_inst

    # Mock Explainer response
    mock_exp_resp = MagicMock()
    mock_exp_resp.text = "The East region has the highest average sales at 300.0."
    mock_exp_inst = MagicMock()
    mock_exp_inst.models.generate_content.return_value = mock_exp_resp
    mock_exp_client.return_value = mock_exp_inst

    profile = profile_dataframe(sample_df)
    res = answer_dataset_question(
        df=sample_df,
        profile=profile,
        user_question="Which region has the highest average sales?",
        api_key="DUMMY_KEY"
    )

    assert res["is_supported"] is True
    assert res["plan"]["operation"] == "groupby_aggregate"
    assert res["execution_result"]["status"] == "success"
    assert "300.0" in res["answer"]
