import unittest
import pandas as pd
import plotly.graph_objects as go

from src.profiler import profile_dataframe
from src.visualizer import (
    create_numeric_histogram,
    create_category_barchart,
    create_groupby_barchart,
    create_time_trend_chart,
    create_correlation_heatmap,
    generate_all_visualizations
)


class TestVisualizer(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "id": [f"REC_{i}" for i in range(1, 11)],  # Identifier
            "category": ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B"],  # 2 categories
            "amount": [100, 200, 150, 250, 300, 350, 400, 450, 500, 550],  # Numeric with variance
            "constant_num": [42, 42, 42, 42, 42, 42, 42, 42, 42, 42],  # Constant -> no chart
            "date": [
                "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05",
                "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-10"
            ],
            "text": [
                "Detailed comment describing product performance and user feedback." for _ in range(10)
            ]
        })
        self.profile = profile_dataframe(self.df)

    def test_numeric_histogram_creation(self):
        fig = create_numeric_histogram(self.df, "amount", self.profile)
        self.assertIsInstance(fig, go.Figure)

        # Constant column must return None (avoid meaningless charts)
        fig_const = create_numeric_histogram(self.df, "constant_num", self.profile)
        self.assertIsNone(fig_const)

        # Non-numeric must return None
        fig_cat = create_numeric_histogram(self.df, "category", self.profile)
        self.assertIsNone(fig_cat)

    def test_category_barchart_creation(self):
        fig = create_category_barchart(self.df, "category", self.profile)
        self.assertIsInstance(fig, go.Figure)

        # Long text column must return None
        fig_text = create_category_barchart(self.df, "text", self.profile)
        self.assertIsNone(fig_text)

    def test_groupby_barchart_creation(self):
        fig = create_groupby_barchart(self.df, "category", "amount", agg_func="mean", profile=self.profile)
        self.assertIsInstance(fig, go.Figure)

        # Non-numeric measure must return None
        fig_invalid = create_groupby_barchart(self.df, "category", "text", profile=self.profile)
        self.assertIsNone(fig_invalid)

    def test_time_trend_chart_creation(self):
        fig = create_time_trend_chart(self.df, "date", num_column="amount", profile=self.profile)
        self.assertIsInstance(fig, go.Figure)

        # Non-date must return None
        fig_non_date = create_time_trend_chart(self.df, "category", profile=self.profile)
        self.assertIsNone(fig_non_date)

    def test_correlation_heatmap_creation(self):
        # Only 1 numeric column with variance in df ('amount') -> should return None
        fig_single = create_correlation_heatmap(self.df, ["amount"], self.profile)
        self.assertIsNone(fig_single)

        # Add second numeric column
        df_multi = self.df.copy()
        df_multi["profit"] = df_multi["amount"] * 0.2
        fig_multi = create_correlation_heatmap(df_multi, ["amount", "profit"])
        self.assertIsInstance(fig_multi, go.Figure)

    def test_generate_all_visualizations_on_sales_test(self):
        try:
            df_sales = pd.read_csv("sales_test.csv")
            figs = generate_all_visualizations(df_sales)
            
            self.assertIn("sales", figs["histograms"])
            self.assertIn("product", figs["category_charts"])
            self.assertIn("date", figs["time_charts"])
            self.assertIsInstance(figs["correlation_heatmap"], go.Figure)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    print("\n==============================")
    print("RUNNING VISUALIZER TEST SUITE")
    print("==============================")
    unittest.main()
