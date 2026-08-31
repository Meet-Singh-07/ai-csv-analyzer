import unittest
import pandas as pd
import numpy as np

from src.quality import check_data_quality


class TestDataQuality(unittest.TestCase):

    def setUp(self):
        # Generic synthetic dataset with known properties:
        # - 10 rows
        # - col_a: 0% missing, 1 outlier (100)
        # - col_b: 40% missing (4 NaNs -> significant >= 35%)
        # - col_c: 10% missing (1 NaN -> below 35% threshold)
        # - col_d: strings with 1 duplicate row
        self.test_df = pd.DataFrame({
            "num_normal": [10, 12, 11, 13, 12, 11, 14, 13, 12, 100],  # 100 is outlier
            "high_missing": [1.0, 2.0, np.nan, 4.0, np.nan, np.nan, 7.0, np.nan, 9.0, 10.0],  # 4/10 = 40%
            "low_missing": ["a", "b", "c", "d", "e", "f", "g", "h", "i", np.nan],  # 1/10 = 10%
            "category": ["X", "Y", "Z", "X", "Y", "Z", "X", "Y", "Z", "X"]
        })

    def test_missing_values_reported_for_every_column(self):
        result = check_data_quality(self.test_df)
        
        # Must report for all columns
        self.assertEqual(len(result["missing_overview"]), 4)
        self.assertEqual(result["missing_counts"]["num_normal"], 0)
        self.assertEqual(result["missing_percentages"]["num_normal"], 0.0)

        self.assertEqual(result["missing_counts"]["high_missing"], 4)
        self.assertEqual(result["missing_percentages"]["high_missing"], 40.0)

        self.assertEqual(result["missing_counts"]["low_missing"], 1)
        self.assertEqual(result["missing_percentages"]["low_missing"], 10.0)

    def test_significant_missing_flagged_at_35_percent_threshold(self):
        result = check_data_quality(self.test_df, missing_threshold=35.0)

        # Only high_missing (40%) should be flagged as significant
        self.assertIn("high_missing", result["significant_missing_columns"])
        self.assertEqual(result["significant_missing_columns"]["high_missing"], 40.0)

        # low_missing (10%) must NOT be flagged as significant
        self.assertNotIn("low_missing", result["significant_missing_columns"])
        self.assertNotIn("num_normal", result["significant_missing_columns"])

    def test_duplicate_row_detection(self):
        # Create DataFrame with exact duplicate rows
        df_dupes = pd.DataFrame({
            "id": [1, 2, 3, 1],
            "val": ["A", "B", "C", "A"]
        })
        result = check_data_quality(df_dupes)
        self.assertEqual(result["duplicate_rows"], 1)
        self.assertEqual(result["duplicate_percent"], 25.0)

    def test_numeric_outlier_detection_iqr(self):
        result = check_data_quality(self.test_df)

        # num_normal has an outlier: 100
        self.assertIn("num_normal", result["outliers"])
        self.assertEqual(result["outliers"]["num_normal"], 1)

        details = result["outlier_details"]["num_normal"]
        self.assertIn("lower_bound", details)
        self.assertIn("upper_bound", details)
        self.assertIn("iqr", details)
        self.assertGreater(100, details["upper_bound"])

    def test_messy_students_file_if_present(self):
        try:
            df_students = pd.read_csv("messy_students.csv")
            result = check_data_quality(df_students)

            # messy_students has 10 rows:
            # marks has 4 missing -> 40% (significant >= 35%)
            # city has 1 missing -> 10% (not significant)
            # age has outlier 200
            # 1 duplicate row
            self.assertEqual(result["total_rows"], 10)
            self.assertIn("marks", result["significant_missing_columns"])
            self.assertNotIn("city", result["significant_missing_columns"])
            self.assertEqual(result["duplicate_rows"], 1)
            self.assertIn("age", result["outliers"])
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    print("\n==============================")
    print("RUNNING DATA QUALITY TEST SUITE")
    print("==============================")

    # Run direct demonstration on sample dataset
    try:
        sample_df = pd.read_csv("messy_students.csv")
        print("\nLoaded 'messy_students.csv' (shape:", sample_df.shape, "):")
        report = check_data_quality(sample_df)
        
        print("\nA. Missing Values for Every Column:")
        for col, info in report["missing_overview"].items():
            print(f"   - {col:10s} | Missing Count: {info['missing_count']:2d} | Missing %: {info['missing_percent']:5.1f}%")

        print(f"\nB. Problematic Columns (>= {report['missing_threshold']}% missing):")
        if report["significant_missing_columns"]:
            for col, pct in report["significant_missing_columns"].items():
                print(f"   - [FLAGGED] {col}: {pct:.1f}% missing")
        else:
            print("   - None")

        print(f"\nC. Duplicate Rows: {report['duplicate_rows']} ({report['duplicate_percent']}%)")

        print("\nD. Numeric Outliers (IQR Method):")
        for col, count in report["outliers"].items():
            d = report["outlier_details"][col]
            print(f"   - {col}: {count} outlier(s) | Bounds: [{d['lower_bound']:.1f}, {d['upper_bound']:.1f}] | Q1: {d['q1']:.1f}, Q3: {d['q3']:.1f}, IQR: {d['iqr']:.1f}")

    except Exception as e:
        print(f"Sample run note: {e}")

    print("\n------------------------------")
    print("Unit Tests:")
    unittest.main()