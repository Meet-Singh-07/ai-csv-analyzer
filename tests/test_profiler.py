import pytest
import pandas as pd
import numpy as np

from src.profiler import profile_dataframe, create_llm_metadata


def test_profiler_row_and_column_counts():
    df = pd.DataFrame({
        "col_a": [1, 2, 3, 4, 5],
        "col_b": ["a", "b", "c", "d", "e"],
        "col_c": [10.0, 20.0, 30.0, 40.0, 50.0]
    })
    profile = profile_dataframe(df)
    assert profile["rows"] == 5
    assert profile["columns"] == 3


def test_profiler_duplicate_count():
    df = pd.DataFrame({
        "id": [1, 2, 1, 2, 3],
        "val": ["A", "B", "A", "B", "C"]
    })
    profile = profile_dataframe(df)
    assert profile["duplicate_rows"] == 2


def test_profiler_missing_values():
    df = pd.DataFrame({
        "complete_col": [1, 2, 3, 4, 5],
        "partial_null": [1.0, np.nan, 3.0, np.nan, 5.0]  # 2 missing (40%)
    })
    profile = profile_dataframe(df)
    chars = profile["column_characteristics"]
    
    assert chars["complete_col"]["missing_count"] == 0
    assert chars["complete_col"]["missing_percent"] == 0.0

    assert chars["partial_null"]["missing_count"] == 2
    assert chars["partial_null"]["missing_percent"] == 40.0


def test_profiler_numeric_detection_evidence():
    df = pd.DataFrame({
        "num_col": [10.0, 20.0, 30.0, 40.0, 50.0]
    })
    profile = profile_dataframe(df)
    info = profile["column_characteristics"]["num_col"]

    assert info["min"] == 10.0
    assert info["max"] == 50.0
    assert info["mean"] == 30.0
    assert info["median"] == 30.0
    assert info["std"] > 0


def test_profiler_date_evidence():
    df = pd.DataFrame({
        "iso_date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
        "non_date": ["category_x", "category_y", "category_z", "category_w"]
    })
    profile = profile_dataframe(df)
    chars = profile["column_characteristics"]

    assert chars["iso_date"]["date_parse_ratio"] == 1.0
    assert chars["non_date"]["date_parse_ratio"] == 0.0


def test_profiler_text_evidence():
    df = pd.DataFrame({
        "free_text": [
            "This is the first long natural language sentence with detailed customer feedback.",
            "Another independent description containing rich textual data for statistical analysis.",
            "Short sentence.",
            "A fourth comprehensive review of user performance and product satisfaction."
        ]
    })
    profile = profile_dataframe(df)
    info = profile["column_characteristics"]["free_text"]

    assert info["average_length"] > 15
    assert info["min_length"] > 0
    assert info["max_length"] >= info["min_length"]
    assert info["unique_ratio"] == 1.0


def test_profiler_llm_metadata_generation():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    profile = profile_dataframe(df)
    metadata = create_llm_metadata(df, profile)

    assert metadata["row_count"] == 2
    assert metadata["column_count"] == 2
    assert metadata["duplicate_rows"] == 0
    assert "columns" in metadata
    assert "a" in metadata["columns"]
    assert "b" in metadata["columns"]


if __name__ == "__main__":
    pytest.main(["-v", __file__])