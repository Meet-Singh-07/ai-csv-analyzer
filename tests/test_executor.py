import unittest
import pandas as pd
import numpy as np

from src.executor import (
    execute_analysis_item,
    execute_plan,
    execute_numeric_summary,
    execute_categorical_distribution,
    execute_groupby_aggregate,
    execute_top_n,
    execute_time_record_count,
    execute_year_distribution,
    execute_text_statistics
)


class TestExecutor(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "region": ["North", "South", "North", "East", "West", "North", "South"],
            "sales": [100.0, 200.0, 150.0, 300.0, 250.0, 120.0, 180.0],
            "year": [2020, 2021, 2020, 2022, 2021, 2020, 2021],
            "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06", "2026-01-07"],
            "notes": [
                "Good regional performance.",
                "Customer demand exceeded initial quarterly forecasts.",
                "Standard weekly shipment.",
                "Exceptional sales spike due to promotion.",
                "Consistent baseline transactions.",
                "Follow up required on inventory.",
                "Strong closing numbers for regional quota."
            ]
        })

    # ==================================================
    # 1. VALID OPERATION TESTS
    # ==================================================

    def test_numeric_summary_success(self):
        item = {"operation": "numeric_summary", "columns": ["sales"]}
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["operation"], "numeric_summary")
        self.assertEqual(result["data"]["count"], 7)
        self.assertEqual(result["data"]["min"], 100.0)
        self.assertEqual(result["data"]["max"], 300.0)
        self.assertIn("summary_facts", result)

    def test_categorical_distribution_success(self):
        item = {"operation": "categorical_distribution", "columns": ["region"], "parameters": {"top_n": 5}}
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["operation"], "categorical_distribution")
        self.assertEqual(len(result["data"]), 4)  # North, South, East, West
        self.assertEqual(result["summary_facts"]["most_common_category"], "North")

    def test_groupby_aggregate_success(self):
        item = {
            "operation": "groupby_aggregate",
            "columns": ["region", "sales"],
            "parameters": {"agg_func": "mean"}
        }
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["operation"], "groupby_aggregate")
        self.assertGreater(len(result["data"]), 0)
        self.assertEqual(result["summary_facts"]["aggregation"], "mean")

    def test_top_n_success(self):
        item = {
            "operation": "top_n",
            "columns": ["region", "sales"],
            "parameters": {"n": 3, "ascending": False}
        }
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["operation"], "top_n")
        self.assertLessEqual(len(result["data"]), 3)

    def test_time_record_count_success(self):
        item = {"operation": "time_record_count", "columns": ["date"]}
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["operation"], "time_record_count")
        self.assertGreater(len(result["data"]), 0)

    def test_year_distribution_success(self):
        item = {"operation": "year_distribution", "columns": ["year"]}
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["operation"], "year_distribution")
        self.assertEqual(result["summary_facts"]["min_year"], 2020)
        self.assertEqual(result["summary_facts"]["max_year"], 2022)

    def test_text_statistics_success(self):
        item = {"operation": "text_statistics", "columns": ["notes"]}
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["operation"], "text_statistics")
        self.assertEqual(result["data"]["non_empty_count"], 7)
        self.assertGreater(result["data"]["avg_char_length"], 15)

    # ==================================================
    # 2. SECURITY & VALIDATION BOUNDARY TESTS
    # ==================================================

    def test_reject_unknown_operation(self):
        # Attempt malicious or unsupported operation
        for op in ["eval", "exec", "os_system", "custom_script", "__import__"]:
            item = {"operation": op, "columns": ["sales"]}
            result = execute_analysis_item(self.df, item)
            self.assertEqual(result["status"], "error")
            self.assertIn("Unsupported or unknown operation", result["error"])

    def test_reject_nonexistent_column(self):
        item = {"operation": "numeric_summary", "columns": ["non_existent_column"]}
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "error")
        self.assertIn("not found in dataset", result["error"])

    def test_reject_type_mismatch_numeric_summary(self):
        # Passing text column to numeric summary
        item = {"operation": "numeric_summary", "columns": ["notes"]}
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "error")
        self.assertIn("not a valid numeric data type", result["error"])

    def test_reject_type_mismatch_groupby_target(self):
        # Passing text column as target numeric metric in groupby
        item = {"operation": "groupby_aggregate", "columns": ["region", "notes"]}
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "error")
        self.assertIn("must be numeric", result["error"])

    def test_insufficient_columns_groupby(self):
        item = {"operation": "groupby_aggregate", "columns": ["region"]}
        result = execute_analysis_item(self.df, item)
        self.assertEqual(result["status"], "error")
        self.assertIn("requires exactly 2 columns", result["error"])

    def test_parameter_clamping_and_fallback(self):
        # Test extreme top_n and invalid agg_func
        item = {
            "operation": "groupby_aggregate",
            "columns": ["region", "sales"],
            "parameters": {"top_n": 999999, "agg_func": "MALICIOUS_FUNC"}
        }
        result = execute_analysis_item(self.df, item)
        # Should fallback to mean safely
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["summary_facts"]["aggregation"], "mean")

    def test_execute_plan_batch(self):
        plan = {
            "analyses": [
                {"operation": "numeric_summary", "columns": ["sales"]},
                {"operation": "categorical_distribution", "columns": ["region"]},
                {"operation": "invalid_op", "columns": ["sales"]}  # Invalid item handled gracefully
            ]
        }
        results = execute_plan(self.df, plan)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["status"], "success")
        self.assertEqual(results[1]["status"], "success")
        self.assertEqual(results[2]["status"], "error")


if __name__ == "__main__":
    print("\n==============================")
    print("RUNNING EXECUTOR TEST SUITE")
    print("==============================")
    unittest.main()
