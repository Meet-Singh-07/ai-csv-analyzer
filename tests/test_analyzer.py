import unittest
import pandas as pd
import numpy as np

from src.profiler import profile_dataframe
from src.analyzer import (
    analyze_dataset,
    compute_numeric_summaries,
    compute_categorical_distributions,
    compute_text_statistics,
    compute_datetime_analyses,
    compute_year_distributions,
    compute_correlations
)


class TestAnalyzer(unittest.TestCase):

    def setUp(self):
        # Synthetic generic dataset containing:
        # - numeric continuous columns with correlation (price, discount)
        # - numeric year column (constructed_year)
        # - low cardinality category (status)
        # - high cardinality ID (record_id)
        # - natural language text (review_comments)
        # - date string (event_date)
        self.df = pd.DataFrame({
            "record_id": [f"ID_{i:04d}" for i in range(1, 21)],  # 20 unique IDs -> should be skipped in categorical dist
            "price": [100.0, 120.0, 150.0, 130.0, 140.0, 160.0, 180.0, 200.0, 220.0, 210.0,
                      110.0, 125.0, 145.0, 135.0, 155.0, 165.0, 185.0, 205.0, 225.0, 215.0],
            "discount": [10.0, 12.0, 15.0, 13.0, 14.0, 16.0, 18.0, 20.0, 22.0, 21.0,
                         11.0, 12.5, 14.5, 13.5, 15.5, 16.5, 18.5, 20.5, 22.5, 21.5],  # Perfectly correlated with price
            "constructed_year": [2010, 2012, 2015, 2012, 2018, 2020, 2015, 2012, 2018, 2020,
                                 2010, 2012, 2015, 2012, 2018, 2020, 2015, 2012, 2018, 2020],
            "status": ["Active", "Pending", "Active", "Closed", "Active", "Pending", "Active", "Closed", "Active", "Pending",
                       "Active", "Pending", "Active", "Closed", "Active", "Pending", "Active", "Closed", "Active", "Pending"],
            "review_comments": [
                "This is a comprehensive customer review explaining the overall product satisfaction and features.",
                "Another detailed piece of textual feedback about service performance and delivery experience.",
                "Short note about delivery.",
                "Customer mentioned that the item arrived on time and in great condition with good packaging.",
                "Excellent support provided by the engineering team during setup and initial configuration.",
                "Good product overall with few minor defects observed after two weeks of continuous operation.",
                "The experience was average and could be improved with better documentation and training videos.",
                "Outstanding value for money compared to other competing solutions currently in the market.",
                "Feedback recorded during weekly satisfaction call with the account management team.",
                "Highly recommended for enterprise deployments needing high reliability and data integrity.",
                "This is a comprehensive customer review explaining the overall product satisfaction and features.",
                "Another detailed piece of textual feedback about service performance and delivery experience.",
                "Short note about delivery.",
                "Customer mentioned that the item arrived on time and in great condition with good packaging.",
                "Excellent support provided by the engineering team during setup and initial configuration.",
                "Good product overall with few minor defects observed after two weeks of continuous operation.",
                "The experience was average and could be improved with better documentation and training videos.",
                "Outstanding value for money compared to other competing solutions currently in the market.",
                "Feedback recorded during weekly satisfaction call with the account management team.",
                "Highly recommended for enterprise deployments needing high reliability and data integrity."
            ],
            "event_date": [
                "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05",
                "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-10",
                "2026-01-11", "2026-01-12", "2026-01-13", "2026-01-14", "2026-01-15",
                "2026-01-16", "2026-01-17", "2026-01-18", "2026-01-19", "2026-01-20"
            ]
        })
        self.profile = profile_dataframe(self.df)

    def test_numeric_summaries(self):
        summaries = compute_numeric_summaries(self.df, self.profile)
        self.assertIn("price", summaries)
        self.assertIn("discount", summaries)

        price_stats = summaries["price"]
        self.assertEqual(price_stats["count"], 20)
        self.assertEqual(price_stats["min"], 100.0)
        self.assertEqual(price_stats["max"], 225.0)
        self.assertIn("mean", price_stats)
        self.assertIn("median", price_stats)
        self.assertIn("std", price_stats)

    def test_categorical_distributions_avoids_identifiers(self):
        distributions = compute_categorical_distributions(self.df, self.profile)
        
        # 'status' (3 unique values) must be included
        self.assertIn("status", distributions)
        status_info = distributions["status"]
        self.assertEqual(status_info["unique_categories"], 3)
        self.assertEqual(len(status_info["top_categories"]), 3)

        # 'record_id' (high uniqueness identifier) must NOT be included
        self.assertNotIn("record_id", distributions)

        # 'review_comments' (long text) must NOT be included
        self.assertNotIn("review_comments", distributions)

    def test_text_statistics(self):
        text_stats = compute_text_statistics(self.df, self.profile)
        
        # 'review_comments' must have text statistics
        self.assertIn("review_comments", text_stats)
        stats = text_stats["review_comments"]
        self.assertEqual(stats["non_empty_count"], 20)
        self.assertGreater(stats["avg_char_length"], 20)
        self.assertGreater(stats["avg_word_count"], 3)
        self.assertIn("min_char_length", stats)
        self.assertIn("max_char_length", stats)

    def test_datetime_analyses(self):
        dt_analyses = compute_datetime_analyses(self.df, self.profile)
        self.assertIn("event_date", dt_analyses)
        info = dt_analyses["event_date"]
        self.assertEqual(info["earliest_date"], "2026-01-01")
        self.assertEqual(info["latest_date"], "2026-01-20")
        self.assertEqual(info["total_parsed"], 20)
        self.assertGreater(len(info["records_over_time"]), 0)

    def test_year_distributions(self):
        year_dist = compute_year_distributions(self.df, self.profile)
        self.assertIn("constructed_year", year_dist)
        info = year_dist["constructed_year"]
        self.assertEqual(info["min_year"], 2010)
        self.assertEqual(info["max_year"], 2020)
        self.assertIn("most_common_year", info)
        self.assertGreater(len(info["distribution"]), 0)

    def test_correlations(self):
        corr = compute_correlations(self.df, self.profile)
        self.assertIn("price", corr["columns"])
        self.assertIn("discount", corr["columns"])
        self.assertAlmostEqual(corr["matrix"]["price"]["discount"], 1.0, places=2)
        self.assertGreater(len(corr["strong_pairs"]), 0)

    def test_full_analyzer_on_sales_test(self):
        try:
            df_sales = pd.read_csv("sales_test.csv")
            results = analyze_dataset(df_sales)
            
            # sales_test has: date, product, region, sales, profit, quantity
            self.assertIn("sales", results["numeric_summaries"])
            self.assertIn("product", results["categorical_distributions"])
            self.assertIn("date", results["datetime_analyses"])
            self.assertGreater(len(results["correlation_analysis"]["columns"]), 1)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    print("\n==============================")
    print("RUNNING ANALYZER TEST SUITE")
    print("==============================")

    try:
        df_sales = pd.read_csv("sales_test.csv")
        print("\nDemonstration on 'sales_test.csv':")
        results = analyze_dataset(df_sales)
        
        print("\n1. Numeric Summaries:")
        for col, stats in results["numeric_summaries"].items():
            print(f"   - {col:10s} -> mean: {stats['mean']}, median: {stats['median']}, min: {stats['min']}, max: {stats['max']}")

        print("\n2. Categorical Distributions:")
        for col, info in results["categorical_distributions"].items():
            top = [f"{c['value']} ({c['count']})" for c in info["top_categories"][:3]]
            print(f"   - {col:10s} -> {', '.join(top)}")

        print("\n3. Datetime Analyses:")
        for col, dt in results["datetime_analyses"].items():
            print(f"   - {col:10s} -> Span: {dt['earliest_date']} to {dt['latest_date']} ({dt['total_parsed']} records)")

        print("\n4. Correlations:")
        print(f"   - Columns analyzed: {results['correlation_analysis']['columns']}")
        for pair in results["correlation_analysis"]["strong_pairs"]:
            print(f"   - Strong Pair: {pair['column_1']} & {pair['column_2']} (r = {pair['correlation']})")

    except Exception as e:
        print(f"Note: {e}")

    print("\n------------------------------")
    print("Unit Tests:")
    unittest.main()
