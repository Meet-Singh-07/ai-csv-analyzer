import unittest
from src.explainer import (
    explain_result,
    format_deterministic_fallback,
    UNMAPPABLE_FALLBACK
)


class TestExplainer(unittest.TestCase):

    def test_fallback_groupby_aggregate(self):
        calculated_result = {
            "status": "success",
            "operation": "groupby_aggregate",
            "columns": ["category", "sales"],
            "data": [
                {"category": "Electronics", "mean_sales": 245000.0},
                {"category": "Apparel", "mean_sales": 120000.0}
            ],
            "summary_facts": {
                "group_column": "category",
                "target_column": "sales",
                "aggregation": "mean",
                "highest_group": "Electronics",
                "highest_value": 245000.0
            }
        }

        explanation = format_deterministic_fallback(calculated_result)
        self.assertIn("Electronics", explanation)
        self.assertIn("245000.0", explanation)

    def test_fallback_top_n(self):
        calculated_result = {
            "status": "success",
            "operation": "top_n",
            "columns": ["region", "revenue"],
            "data": [{"region": "East", "revenue": 500000.0}],
            "summary_facts": {
                "entity_column": "region",
                "metric_column": "revenue",
                "rank_1_entity": "East",
                "rank_1_value": 500000.0
            }
        }

        explanation = format_deterministic_fallback(calculated_result)
        self.assertIn("East", explanation)
        self.assertIn("500000.0", explanation)

    def test_fallback_numeric_summary(self):
        calculated_result = {
            "status": "success",
            "operation": "numeric_summary",
            "columns": ["price"],
            "data": {"mean": 45.5, "min": 10.0, "max": 99.0},
            "summary_facts": {
                "target_column": "price",
                "mean_value": 45.5,
                "min_value": 10.0,
                "max_value": 99.0
            }
        }

        explanation = format_deterministic_fallback(calculated_result)
        self.assertIn("45.5", explanation)
        self.assertIn("10.0", explanation)
        self.assertIn("99.0", explanation)

    def test_explain_result_with_fallback_on_api_failure(self):
        # Passing invalid api_key should gracefully trigger fallback without crashing
        calculated_result = {
            "status": "success",
            "operation": "categorical_distribution",
            "columns": ["status"],
            "data": [{"category": "Active", "count": 80, "percentage": 80.0}],
            "summary_facts": {
                "target_column": "status",
                "most_common_category": "Active",
                "most_common_count": 80,
                "most_common_percentage": 80.0
            }
        }

        explanation = explain_result(
            user_question="What is the most common status?",
            calculated_result=calculated_result,
            api_key="INVALID_TEST_KEY"
        )
        self.assertIn("Active", explanation)
        self.assertIn("80", explanation)

    def test_unmappable_fallback_on_error(self):
        error_result = {
            "status": "error",
            "error": "Column not found"
        }
        explanation = explain_result("What is the average?", error_result)
        self.assertEqual(explanation, UNMAPPABLE_FALLBACK)


if __name__ == "__main__":
    print("\n==============================")
    print("RUNNING EXPLAINER TEST SUITE")
    print("==============================")
    unittest.main()
