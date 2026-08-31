import os
import ast
import re
import unittest
import pandas as pd

from src.planner import (
    validate_autonomous_plan,
    plan_user_question,
    ALLOWED_OPERATIONS
)
from src.executor import execute_analysis_item, OPERATION_DISPATCHER
from src.explainer import explain_result


class TestSecurityAndPrivacyAudit(unittest.TestCase):

    def setUp(self):
        self.project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    # ==================================================
    # 1. NO HARDCODED SECRETS IN SOURCE FILES
    # ==================================================

    def test_no_hardcoded_gemini_api_keys_in_source(self):
        """Ensure no API keys (AIzaSy... or AQ....) are hardcoded in python source code."""
        src_dir = os.path.join(self.project_root, "src")
        api_key_regex = re.compile(r"AIza[0-9A-Za-z-_]{35}")

        for root, _, files in os.walk(src_dir):
            for file in files:
                if file.endswith(".py"):
                    filepath = os.path.join(root, file)
                    with open(filepath, "r", encoding="utf-8") as f:
                        content = f.read()
                        matches = api_key_regex.findall(content)
                        self.assertEqual(
                            len(matches), 0,
                            f"Hardcoded API key pattern found in {file}: {matches}"
                        )

    # ==================================================
    # 2. .ENV IGNORED BY GIT
    # ==================================================

    def test_env_is_in_gitignore(self):
        gitignore_path = os.path.join(self.project_root, ".gitignore")
        self.assertTrue(os.path.exists(gitignore_path), ".gitignore file must exist.")
        with open(gitignore_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines()]
        self.assertIn(".env", lines, ".env must be explicitly ignored in .gitignore.")

    # ==================================================
    # 3. ZERO EVAL / ZERO EXEC IN APPLICATION SOURCE
    # ==================================================

    def test_ast_prohibits_eval_and_exec_in_src(self):
        """Use Python AST parser to strictly verify zero eval() or exec() calls exist in src/."""
        src_dir = os.path.join(self.project_root, "src")

        for root, _, files in os.walk(src_dir):
            for file in files:
                if file.endswith(".py"):
                    filepath = os.path.join(root, file)
                    with open(filepath, "r", encoding="utf-8") as f:
                        tree = ast.parse(f.read(), filename=file)

                    for node in ast.walk(tree):
                        if isinstance(node, ast.Call):
                            if isinstance(node.func, ast.Name):
                                self.assertNotIn(
                                    node.func.id, ["eval", "exec"],
                                    f"Forbidden function call '{node.func.id}()' found in {file} (line {node.lineno})."
                                )

    # ==================================================
    # 4. COLUMN NAME & OPERATION INJECTION PROTECTION
    # ==================================================

    def test_gemini_injected_columns_rejected(self):
        metadata = {"columns": {"real_col": {"dtype": "int64"}}}
        malicious_plan = {
            "analyses": [
                {"operation": "numeric_summary", "columns": ["real_col; DROP TABLE users;--"]},
                {"operation": "numeric_summary", "columns": ["__import__('os').system('ls')"]}
            ]
        }
        validated = validate_autonomous_plan(malicious_plan, metadata)
        self.assertEqual(len(validated["analyses"]), 0)

    def test_gemini_injected_operations_rejected(self):
        metadata = {"columns": {"real_col": {"dtype": "int64"}}}
        malicious_plan = {
            "analyses": [
                {"operation": "os.system", "columns": ["real_col"]},
                {"operation": "subprocess.Popen", "columns": ["real_col"]}
            ]
        }
        validated = validate_autonomous_plan(malicious_plan, metadata)
        self.assertEqual(len(validated["analyses"]), 0)

    # ==================================================
    # 5. EXECUTOR SECURITY BOUNDARY
    # ==================================================

    def test_executor_refuses_arbitrary_code_injection(self):
        df = pd.DataFrame({"score": [10, 20, 30]})
        
        # Test code injection attempts
        injections = [
            {"operation": "eval", "columns": ["score"]},
            {"operation": "exec", "columns": ["score"]},
            {"operation": "__import__('os').system('echo pwned')", "columns": ["score"]}
        ]
        for item in injections:
            res = execute_analysis_item(df, item)
            self.assertEqual(res["status"], "error")
            self.assertIn("Unsupported or unknown operation", res["error"])

    # ==================================================
    # 6. EXPLANATIONS CANNOT ALTER RESULT DATA
    # ==================================================

    def test_explanation_immutability(self):
        calc_result = {
            "status": "success",
            "operation": "numeric_summary",
            "columns": ["score"],
            "data": {"mean": 20.0, "min": 10.0, "max": 30.0},
            "summary_facts": {"mean_value": 20.0}
        }
        # Deep copy comparison before and after explain_result
        original_data = dict(calc_result["data"])
        explanation = explain_result("What is the average?", calc_result)
        
        # Calculation data remains strictly unchanged
        self.assertEqual(calc_result["data"], original_data)


if __name__ == "__main__":
    unittest.main()
