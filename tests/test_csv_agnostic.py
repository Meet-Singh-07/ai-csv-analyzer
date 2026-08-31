import unittest
import os
import pandas as pd
import numpy as np

from src.loader import load_csv
from src.profiler import profile_dataframe, create_llm_metadata
from src.quality import check_data_quality
from src.analyzer import analyze_dataset
from src.visualizer import generate_all_visualizations
from src.executor import execute_analysis_item
from src.explainer import format_deterministic_fallback


class TestCSVAgnosticValidation(unittest.TestCase):
    """
    Exhaustive validation across 4 structurally different dataset archetypes
    ensuring 100% CSV-agnostic behavior and zero domain hardcoding.
    """

    # ==================================================
    # 1. NETFLIX-STYLE DATASET (Complex Media & Text)
    # ==================================================
    def test_netflix_archetype(self):
        # Multi-value strings, duration strings, dates, long text, missingness
        df = pd.DataFrame({
            "identifier_code": [f"ID_{i}" for i in range(1, 101)],
            "item_type": ["Format_A" if i % 2 == 0 else "Format_B" for i in range(100)],
            "creation_year": [1990 + (i % 30) for i in range(100)],  # Years 1990-2020
            "date_published": [f"2021-{(i%12)+1:02d}-15" for i in range(100)],
            "tags_multi": ["Tag1, Tag2, Tag3" if i % 3 == 0 else "Tag2, Tag4" for i in range(100)],
            "mixed_units": [f"{i*10} min" if i % 2 == 0 else f"{(i%5)+1} Seasons" for i in range(100)],
            "long_narrative": [
                f"Detailed natural language narrative describing item {i} with background context and characteristics."
                for i in range(100)
            ],
            "sparse_attribute": [f"Attr_{i}" if i < 30 else np.nan for i in range(100)]  # 70% missing (>=35%)
        })

        # Profiler
        profile = profile_dataframe(df)
        self.assertEqual(profile["rows"], 100)
        self.assertEqual(profile["columns"], 8)
        
        # Verify comma ratio detected for multi-value strings
        tags_info = profile["column_characteristics"]["tags_multi"]
        self.assertGreater(tags_info["comma_ratio"], 0.5)

        # Quality Analysis
        quality = check_data_quality(df, profile)
        self.assertIn("sparse_attribute", quality["significant_missing_columns"])
        self.assertEqual(quality["significant_missing_columns"]["sparse_attribute"], 70.0)

        # Automatic EDA
        analysis = analyze_dataset(df, profile)
        # creation_year recognized as year distribution
        self.assertIn("creation_year", analysis["year_distributions"])
        # long_narrative recognized as text statistics
        self.assertIn("long_narrative", analysis["text_statistics"])
        # item_type recognized as categorical distribution
        self.assertIn("item_type", analysis["categorical_distributions"])
        # identifier_code must NOT be in categorical distributions
        self.assertNotIn("identifier_code", analysis["categorical_distributions"])

        # Visualizations
        viz = generate_all_visualizations(df, profile)
        # item_type has category chart
        self.assertIn("item_type", viz["category_charts"])
        # date_published has time chart
        self.assertIn("date_published", viz["time_charts"])
        # long_narrative has NO category bar chart
        self.assertNotIn("long_narrative", viz["category_charts"])

        # Executor
        item = {"operation": "text_statistics", "columns": ["long_narrative"]}
        res = execute_analysis_item(df, item)
        self.assertEqual(res["status"], "success")
        self.assertGreater(res["data"]["avg_word_count"], 5)

        # Explainer fallback
        explanation = format_deterministic_fallback(res)
        self.assertIn("long_narrative", explanation)

    # ==================================================
    # 2. SALES-STYLE DATASET (Dense Numeric & Transactions)
    # ==================================================
    def test_sales_archetype(self):
        # Dense continuous metrics, transactions over dates, categories
        df = pd.DataFrame({
            "txn_date": [f"2026-03-{(i%28)+1:02d}" for i in range(50)],
            "segment": ["Enterprise" if i % 2 == 0 else "Retail" for i in range(50)],
            "revenue": [float((i + 1) * 1000) for i in range(50)],
            "cost": [float((i + 1) * 600) for i in range(50)],
            "units_sold": [int((i % 10) + 1) for i in range(50)]
        })

        profile = profile_dataframe(df)
        quality = check_data_quality(df, profile)
        analysis = analyze_dataset(df, profile)

        # Numeric Summaries
        self.assertIn("revenue", analysis["numeric_summaries"])
        self.assertIn("cost", analysis["numeric_summaries"])
        self.assertIn("units_sold", analysis["numeric_summaries"])

        # Strong correlation between revenue and cost (r = 1.0)
        self.assertIn("revenue", analysis["correlation_analysis"]["columns"])
        self.assertIn("cost", analysis["correlation_analysis"]["columns"])
        self.assertGreater(len(analysis["correlation_analysis"]["strong_pairs"]), 0)

        # Time Analysis
        self.assertIn("txn_date", analysis["datetime_analyses"])

        # Visualizations
        viz = generate_all_visualizations(df, profile)
        self.assertIsNotNone(viz["correlation_heatmap"])
        self.assertIn("txn_date", viz["time_charts"])

        # Executor (groupby_aggregate)
        item = {
            "operation": "groupby_aggregate",
            "columns": ["segment", "revenue"],
            "parameters": {"agg_func": "sum"}
        }
        res = execute_analysis_item(df, item)
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["summary_facts"]["aggregation"], "sum")

    # ==================================================
    # 3. STUDENT-STYLE DATASET (Academic Records, No Dates)
    # ==================================================
    def test_student_archetype(self):
        # Grades, scores, outliers, duplicate student rows, NO date columns
        df = pd.DataFrame({
            "student_id": [f"STU_{i}" for i in range(1, 21)],
            "score": [75.0, 80.0, 85.0, 90.0, 78.0, 82.0, 88.0, 92.0, 74.0, 81.0,
                      86.0, 89.0, 77.0, 83.0, 87.0, 91.0, 76.0, 84.0, 500.0, 85.0],  # 500 is outlier
            "grade_letter": ["A", "B", "B", "A", "C", "B", "A", "A", "C", "B",
                             "B", "A", "C", "B", "A", "A", "C", "B", "A", "B"],
            "dept": ["Science", "Arts", "Science", "Commerce", "Arts", "Science", "Commerce", "Science", "Arts", "Science",
                     "Science", "Arts", "Science", "Commerce", "Arts", "Science", "Commerce", "Science", "Arts", "Science"]
        })

        profile = profile_dataframe(df)
        quality = check_data_quality(df, profile)

        # Score outlier (500) detected via IQR
        self.assertIn("score", quality["outliers"])
        self.assertEqual(quality["outliers"]["score"], 1)

        analysis = analyze_dataset(df, profile)
        # No date columns -> datetime_analyses must be empty
        self.assertEqual(len(analysis["datetime_analyses"]), 0)
        # Grade letter & dept present in categorical distributions
        self.assertIn("grade_letter", analysis["categorical_distributions"])
        self.assertIn("dept", analysis["categorical_distributions"])

        # Visualizations -> Time charts must be empty
        viz = generate_all_visualizations(df, profile)
        self.assertEqual(len(viz["time_charts"]), 0)
        # Histogram on score present
        self.assertIn("score", viz["histograms"])

        # Executor (top_n)
        item = {
            "operation": "top_n",
            "columns": ["dept", "score"],
            "parameters": {"n": 2, "ascending": False}
        }
        res = execute_analysis_item(df, item)
        self.assertEqual(res["status"], "success")

    # ==================================================
    # 4. MESSY DATASET (Arbitrary Names & Dirty Formats)
    # ==================================================
    def test_messy_arbitrary_archetype(self):
        # Arbitrary column headers, nulls, spaces, irregular formats
        df = pd.DataFrame({
            "col_alpha#1": ["  Alpha  ", "Beta", "  Alpha  ", None, "Gamma", "Beta", "  Alpha  ", "Gamma"],
            "VAR_NUM_X": [10.5, np.nan, 30.2, 40.8, np.nan, 60.1, 70.9, 80.4],
            "flag_col": [1, 1, 1, 1, 1, 1, 1, 1],  # Constant column (0 variance)
            "null_column_all": [np.nan] * 8  # 100% missing
        })

        profile = profile_dataframe(df)
        quality = check_data_quality(df, profile)

        # 100% missing column flagged
        self.assertIn("null_column_all", quality["significant_missing_columns"])
        self.assertEqual(quality["significant_missing_columns"]["null_column_all"], 100.0)

        analysis = analyze_dataset(df, profile)
        # Constant column flag_col must NOT be in numeric summaries
        self.assertNotIn("flag_col", analysis["numeric_summaries"])
        # All null column must NOT be in numeric summaries
        self.assertNotIn("null_column_all", analysis["numeric_summaries"])
        # VAR_NUM_X has summary
        self.assertIn("VAR_NUM_X", analysis["numeric_summaries"])

        viz = generate_all_visualizations(df, profile)
        # flag_col has no histogram
        self.assertNotIn("flag_col", viz["histograms"])


if __name__ == "__main__":
    print("\n==============================")
    print("RUNNING CSV-AGNOSTIC VALIDATION")
    print("==============================")
    unittest.main()
