import json
from unittest.mock import MagicMock, patch
import pytest
import pandas as pd

from src.profiler import profile_dataframe, create_llm_metadata
from src.planner import (
    validate_autonomous_plan,
    create_analysis_plan,
    plan_user_question,
    ALLOWED_OPERATIONS
)


@pytest.fixture
def sample_metadata():
    df = pd.DataFrame({
        "sales": [100, 200, 300],
        "region": ["North", "South", "East"],
        "date": ["2026-01-01", "2026-01-02", "2026-01-03"]
    })
    profile = profile_dataframe(df)
    return create_llm_metadata(df, profile)


# ==================================================
# 1. VALIDATOR TESTS (DETERMINISTIC)
# ==================================================

def test_validate_plan_valid_response(sample_metadata):
    raw_plan = {
        "analyses": [
            {"operation": "numeric_summary", "columns": ["sales"]},
            {"operation": "categorical_distribution", "columns": ["region"]}
        ]
    }
    validated = validate_autonomous_plan(raw_plan, sample_metadata)
    assert len(validated["analyses"]) == 2
    assert validated["analyses"][0]["operation"] == "numeric_summary"
    assert validated["analyses"][1]["operation"] == "categorical_distribution"


def test_validate_plan_filters_invalid_operation(sample_metadata):
    raw_plan = {
        "analyses": [
            {"operation": "numeric_summary", "columns": ["sales"]},
            {"operation": "UNSUPPORTED_MALICIOUS_OP", "columns": ["sales"]}
        ]
    }
    validated = validate_autonomous_plan(raw_plan, sample_metadata)
    assert len(validated["analyses"]) == 1
    assert validated["analyses"][0]["operation"] == "numeric_summary"


def test_validate_plan_filters_invalid_column(sample_metadata):
    raw_plan = {
        "analyses": [
            {"operation": "numeric_summary", "columns": ["sales"]},
            {"operation": "numeric_summary", "columns": ["non_existent_column"]}
        ]
    }
    validated = validate_autonomous_plan(raw_plan, sample_metadata)
    assert len(validated["analyses"]) == 1
    assert validated["analyses"][0]["columns"] == ["sales"]


def test_validate_plan_empty_or_malformed(sample_metadata):
    assert validate_autonomous_plan({}, sample_metadata) == {"analyses": []}
    assert validate_autonomous_plan({"analyses": "invalid_type"}, sample_metadata) == {"analyses": []}
    assert validate_autonomous_plan({"analyses": []}, sample_metadata) == {"analyses": []}


# ==================================================
# 2. MOCKED GEMINI PLANNER TESTS (NO LIVE API CALL)
# ==================================================

@patch("src.planner.get_gemini_client")
def test_create_analysis_plan_mocked(mock_get_client, sample_metadata):
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = json.dumps({
        "analyses": [
            {"operation": "numeric_summary", "columns": ["sales"]},
            {"operation": "categorical_distribution", "columns": ["region"]}
        ]
    })
    mock_client.models.generate_content.return_value = mock_response
    mock_get_client.return_value = mock_client

    plan = create_analysis_plan(sample_metadata, api_key="DUMMY_KEY")
    assert len(plan["analyses"]) == 2
    assert plan["analyses"][0]["operation"] == "numeric_summary"


@patch("src.planner.get_gemini_client")
def test_plan_user_question_mocked_success(mock_get_client, sample_metadata):
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = json.dumps({
        "is_supported": True,
        "operation": "groupby_aggregate",
        "columns": ["region", "sales"],
        "parameters": {"agg_func": "mean"}
    })
    mock_client.models.generate_content.return_value = mock_response
    mock_get_client.return_value = mock_client

    plan = plan_user_question(
        user_question="What are the average sales by region?",
        metadata=sample_metadata,
        api_key="DUMMY_KEY"
    )
    assert plan is not None
    assert plan["operation"] == "groupby_aggregate"
    assert plan["columns"] == ["region", "sales"]
    assert plan["parameters"]["agg_func"] == "mean"


@patch("src.planner.get_gemini_client")
def test_plan_user_question_mocked_unsupported(mock_get_client, sample_metadata):
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = json.dumps({
        "is_supported": False
    })
    mock_client.models.generate_content.return_value = mock_response
    mock_get_client.return_value = mock_client

    plan = plan_user_question(
        user_question="Predict future revenue next year",
        metadata=sample_metadata,
        api_key="DUMMY_KEY"
    )
    assert plan is None


if __name__ == "__main__":
    pytest.main(["-v", __file__])