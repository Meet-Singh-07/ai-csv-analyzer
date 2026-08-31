import unittest
import io
import pandas as pd
import numpy as np

from src.loader import load_csv
from src.profiler import profile_dataframe, create_llm_metadata
from src.quality import check_data_quality
from src.analyzer import analyze_dataset
from src.visualizer import generate_all_visualizations
from src.planner import validate_autonomous_plan, plan_user_question
from src.executor import execute_analysis_item, execute_plan
from src.explainer import explain_result, UNMAPPABLE_FALLBACK


class DummyUploadFile:
    def __init__(self, content: bytes, name: str = "test.csv"):
        self.content = content
        self.name = name

    def getvalue(self) -> bytes:
        return self.content


class TestReliabilityEdgeCases(unittest.TestCase):
    """
    Exhaustive reliability testing for all edge cases, missing data types,
    API fallbacks, and boundary conditions.
    """

    # ==================================================
    # 1. EMPTY & MALFORMED CSV HANDLING
    # ==================================================

    def test_empty_csv_zero_bytes(self):
        empty_upload = DummyUploadFile(b"")
        with self.assertRaises(ValueError) as ctx:
            load_csv(empty_upload)
        self.assertIn("empty", str(ctx.exception).lower())

    def test_empty_csv_header_only_no_rows(self):
        header_only = DummyUploadFile(b"col_a,col_b\n")
        with self.assertRaises(ValueError) as ctx:
            load_csv(header_only)
        self.assertIn("no data rows", str(ctx.exception).lower())

    def test_malformed_csv_bytes(self):
        # Malformed / binary garbage
        malformed = DummyUploadFile(b"\x00\x01\x02\xff\xfe\x00\x00")
        with self.assertRaises(ValueError):
            load_csv(malformed)

    # ==================================================
    # 2. SINGLE COLUMN DATASETS
    # ==================================================

    def test_single_column_numeric(self):
        df = pd.DataFrame({"single_num": [10.0, 20.0, 30.0, 40.0, 50.0]})
        profile = profile_dataframe(df)
        quality = check_data_quality(df, profile)
        analysis = analyze_dataset(df, profile)
        viz = generate_all_visualizations(df, profile)

        self.assertEqual(profile["columns"], 1)
        self.assertIn("single_num", analysis["numeric_summaries"])
        self.assertEqual(len(analysis["categorical_distributions"]), 0)
        self.assertEqual(len(analysis["correlation_analysis"]["columns"]), 0)
        self.assertIn("single_num", viz["histograms"])

    def test_single_column_categorical(self):
        df = pd.DataFrame({"status": ["Open", "Closed", "Open", "Pending", "Closed"]})
        profile = profile_dataframe(df)
        quality = check_data_quality(df, profile)
        analysis = analyze_dataset(df, profile)
        viz = generate_all_visualizations(df, profile)

        self.assertEqual(profile["columns"], 1)
        self.assertIn("status", analysis["categorical_distributions"])
        self.assertEqual(len(analysis["numeric_summaries"]), 0)
        self.assertIn("status", viz["category_charts"])

    # ==================================================
    # 3. ONLY NUMERIC / ONLY CATEGORICAL
    # ==================================================

    def test_only_numeric_columns(self):
        df = pd.DataFrame({
            "val_1": [1, 2, 3, 4, 5],
            "val_2": [10, 20, 30, 40, 50]
        })
        profile = profile_dataframe(df)
        analysis = analyze_dataset(df, profile)
        viz = generate_all_visualizations(df, profile)

        self.assertEqual(len(analysis["categorical_distributions"]), 0)
        self.assertEqual(len(analysis["datetime_analyses"]), 0)
        self.assertEqual(len(analysis["text_statistics"]), 0)
        self.assertIsNotNone(viz["correlation_heatmap"])

    def test_only_categorical_columns(self):
        df = pd.DataFrame({
            "cat_1": ["A", "B", "A", "B", "A"],
            "cat_2": ["X", "Y", "Z", "X", "Y"]
        })
        profile = profile_dataframe(df)
        analysis = analyze_dataset(df, profile)
        viz = generate_all_visualizations(df, profile)

        self.assertEqual(len(analysis["numeric_summaries"]), 0)
        self.assertIsNone(viz["correlation_heatmap"])
        self.assertEqual(len(viz["histograms"]), 0)
        self.assertEqual(len(viz["category_charts"]), 2)

    # ==================================================
    # 4. HIGH CARDINALITY & 100% MISSING DATA
    # ==================================================

    def test_extreme_high_cardinality_omitted_from_charts(self):
        # 500 unique IDs
        df = pd.DataFrame({
            "unique_uuid": [f"UUID_{i:06d}" for i in range(500)]
        })
        profile = profile_dataframe(df)
        analysis = analyze_dataset(df, profile)
        viz = generate_all_visualizations(df, profile)

        # Must not create a 500-category bar chart
        self.assertEqual(len(analysis["categorical_distributions"]), 0)
        self.assertEqual(len(viz["category_charts"]), 0)

    def test_all_missing_column(self):
        df = pd.DataFrame({
            "valid_col": [1, 2, 3, 4, 5],
            "all_null": [np.nan, np.nan, np.nan, np.nan, np.nan]
        })
        profile = profile_dataframe(df)
        quality = check_data_quality(df, profile)
        analysis = analyze_dataset(df, profile)

        self.assertIn("all_null", quality["significant_missing_columns"])
        self.assertEqual(quality["significant_missing_columns"]["all_null"], 100.0)
        self.assertNotIn("all_null", analysis["numeric_summaries"])

    # ==================================================
    # 5. API UNAVAILABLE & FALLBACK EXPLAINER
    # ==================================================

    def test_explainer_fallback_when_gemini_unavailable(self):
        # Simulating offline / bad key
        result = {
            "status": "success",
            "operation": "numeric_summary",
            "columns": ["amount"],
            "data": {"mean": 150.0, "min": 50.0, "max": 250.0},
            "summary_facts": {
                "target_column": "amount",
                "mean_value": 150.0,
                "min_value": 50.0,
                "max_value": 250.0
            }
        }
        explanation = explain_result(
            user_question="What is the average amount?",
            calculated_result=result,
            api_key="NON_EXISTENT_MOCK_KEY"
        )
        self.assertIn("150.0", explanation)
        self.assertIn("amount", explanation)

    def test_unsupported_user_question(self):
        metadata = {"columns": {"sales": {"dtype": "int64"}}}
        # Passing nonsense / unsupported question
        res = explain_result(
            user_question="Write me a poem about dogs",
            calculated_result=None
        )
        self.assertEqual(res, UNMAPPABLE_FALLBACK)

    # ==================================================
    # 6. EXECUTOR ERROR RECOVERY
    # ==================================================

    def test_executor_graceful_error_on_invalid_plan(self):
        df = pd.DataFrame({"col_a": [1, 2, 3]})
        
        # Nonexistent column
        bad_col_plan = {"operation": "numeric_summary", "columns": ["missing_col"]}
        res = execute_analysis_item(df, bad_col_plan)
        self.assertEqual(res["status"], "error")
        self.assertIn("not found", res["error"])

        # Unknown operation
        bad_op_plan = {"operation": "unsupported_ml_train", "columns": ["col_a"]}
        res_op = execute_analysis_item(df, bad_op_plan)
        self.assertEqual(res_op["status"], "error")
        self.assertIn("Unsupported or unknown operation", res_op["error"])


if __name__ == "__main__":
    print("\n==============================")
    print("RUNNING RELIABILITY & EDGE-CASE SUITE")
    print("==============================")
    unittest.main()
