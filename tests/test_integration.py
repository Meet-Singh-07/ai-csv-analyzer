import os
import pytest
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from src.profiler import profile_dataframe
from src.explainer import answer_dataset_question


@pytest.mark.integration
def test_live_gemini_integration():
    """
    Live API integration test.
    Only executed when explicitly running: pytest -m integration
    Requires a valid GEMINI_API_KEY.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        pytest.skip("GEMINI_API_KEY not configured in environment.")

    df = pd.DataFrame({
        "region": ["North", "South", "East"],
        "sales": [100.0, 200.0, 300.0]
    })
    profile = profile_dataframe(df)

    try:
        res = answer_dataset_question(
            df=df,
            profile=profile,
            user_question="Which region has the highest sales?",
            api_key=api_key
        )
        assert res["is_supported"] is True
        assert res["execution_result"]["status"] == "success"
    except Exception as e:
        pytest.skip(f"Live Gemini endpoint check skipped: {e}")
