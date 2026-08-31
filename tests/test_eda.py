import unittest
import pandas as pd
import plotly.graph_objects as go

from src.profiler import profile_dataframe
from src.analyzer import (
    compute_numeric_summaries,
    compute_categorical_distributions,
    compute_correlations,
    compute_datetime_analyses
)
from src.visualizer import (
    create_numeric_histogram,
    create_category_barchart,
    create_correlation_heatmap,
    create_time_trend_chart
)


class TestEDAAnalyzerAndVisualizer(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
            "product": ["Laptop", "Phone", "Tablet", "Laptop"],
            "sales": [50000.0, 30000.0, 20000.0, 55000.0],
            "profit": [8000.0, 5000.0, 3000.0, 9000.0]
        })
        self.profile = profile_dataframe(self.df)

    def test_analyzer_summaries(self):
        # Numeric summaries
        num_summary = compute_numeric_summaries(self.df, self.profile)
        self.assertIn("sales", num_summary)
        self.assertIn("profit", num_summary)
        self.assertEqual(num_summary["sales"]["min"], 20000.0)
        self.assertEqual(num_summary["sales"]["max"], 55000.0)

        # Categorical distributions
        cat_summary = compute_categorical_distributions(self.df, self.profile)
        self.assertIn("product", cat_summary)
        self.assertEqual(cat_summary["product"]["unique_categories"], 3)

        # Correlation analysis
        corr = compute_correlations(self.df, self.profile)
        self.assertIn("sales", corr["columns"])
        self.assertIn("profit", corr["columns"])
        self.assertAlmostEqual(corr["matrix"]["sales"]["profit"], 1.0, places=1)

        # Datetime analysis
        dt_analysis = compute_datetime_analyses(self.df, self.profile)
        self.assertIn("date", dt_analysis)
        self.assertEqual(dt_analysis["date"]["total_parsed"], 4)

    def test_visualizer_charts(self):
        # Histograms
        hist = create_numeric_histogram(self.df, "sales", self.profile)
        self.assertIsInstance(hist, go.Figure)

        # Category bar charts
        cat_chart = create_category_barchart(self.df, "product", self.profile)
        self.assertIsInstance(cat_chart, go.Figure)

        # Correlation heatmap
        heatmap = create_correlation_heatmap(self.df, ["sales", "profit"], self.profile)
        self.assertIsInstance(heatmap, go.Figure)

        # Time trend charts
        trend = create_time_trend_chart(self.df, "date", num_column="sales", profile=self.profile)
        self.assertIsInstance(trend, go.Figure)


if __name__ == "__main__":
    unittest.main()