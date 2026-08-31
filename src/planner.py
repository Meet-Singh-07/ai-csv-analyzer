import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# ==================================================
# CONFIGURATION
# ==================================================

DEFAULT_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

ALLOWED_OPERATIONS = {
    "numeric_summary",
    "categorical_distribution",
    "groupby_aggregate",
    "top_n",
    "time_record_count",
    "year_distribution",
    "text_statistics",
}


def get_gemini_client(api_key: str = None) -> genai.Client:
    """
    Lazily initialize the Gemini API client.
    """
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Please set it in your .env file or pass it to the function."
        )
    return genai.Client(api_key=key)


# ==================================================
# SYSTEM INSTRUCTIONS
# ==================================================

AUTONOMOUS_PLANNER_INSTRUCTION = """
You are the analysis planning engine for a generic CSV data analysis application.
Your job is to inspect statistical evidence about an unknown dataset and decide which analyses are meaningful.

You are NOT responsible for calculating results.
Python/Pandas will perform all calculations later.

The dataset can belong to ANY domain.
Do NOT assume the dataset is Netflix, sales, students, finance, healthcare, or any specific domain.
Do NOT rely on column names alone; primarily reason from the statistical evidence.

ALLOWED OPERATIONS:
- numeric_summary: Use for meaningful numeric columns.
- categorical_distribution: Use for repeated categorical values with manageable cardinality.
- groupby_aggregate: Use when a grouping column and meaningful numeric column can be combined.
- top_n: Use when ranking entities/categories by a numeric measure is useful.
- time_record_count: Use when a strong date/time column exists.
- year_distribution: Use when a column strongly represents years.
- text_statistics: Use for meaningful natural-language text columns.

Quality over quantity: Return only statistically meaningful analyses. Avoid identifier distributions, thousands-of-category bar charts, or meaningless text distributions.
"""

QUESTION_PLANNER_INSTRUCTION = """
You are a deterministic analysis planning engine for a generic CSV analysis application.
Your job is to translate a user's natural language question into a single, concrete, structured analysis request based strictly on the available dataset evidence.

CRITICAL RULES:
1. You must NEVER generate Python or SQL code.
2. Only map the question to one of the ALLOWED OPERATIONS:
   - numeric_summary: for descriptive statistics, averages, ranges, min/max of a numeric column.
   - categorical_distribution: for frequencies, proportions, or most/least common categories.
   - groupby_aggregate: for metrics grouped by category (e.g. average sales by region, total profit by product).
   - top_n: for ranking top/bottom N items by a metric or count (e.g. top 5 categories, highest 3 products).
   - time_record_count: for counts/trends over time periods.
   - year_distribution: for distribution of records across years.
   - text_statistics: for word count, character length, or text metrics of natural language columns.

3. Verify that the necessary columns exist in the metadata and match the required column types:
   - numeric_summary requires numeric column.
   - groupby_aggregate requires [group_column, target_numeric_column].
   - top_n requires [entity_column, metric_column] or [entity_column].
   - time_record_count requires date/time column.
   - year_distribution requires year or date column.

4. If the question cannot be answered by the available columns, or asks for something unsupported (e.g. forecasting, external knowledge, machine learning models, unsupported arbitrary joins), you MUST set "is_supported": false.

5. NEVER invent column names not present in the provided metadata.
"""


# ==================================================
# SCHEMAS
# ==================================================

AUTONOMOUS_PLAN_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "analyses": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "operation": {
                        "type": "STRING",
                        "enum": list(ALLOWED_OPERATIONS),
                    },
                    "columns": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"}
                    },
                },
                "required": ["operation", "columns"],
            },
        }
    },
    "required": ["analyses"],
}

QUESTION_PLAN_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "is_supported": {"type": "BOOLEAN"},
        "operation": {
            "type": "STRING",
            "enum": list(ALLOWED_OPERATIONS) + ["unsupported"]
        },
        "columns": {
            "type": "ARRAY",
            "items": {"type": "STRING"}
        },
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "agg_func": {
                    "type": "STRING",
                    "enum": ["mean", "sum", "count", "median", "min", "max", "std"]
                },
                "top_n": {"type": "INTEGER"},
                "n": {"type": "INTEGER"},
                "ascending": {"type": "BOOLEAN"},
                "freq": {
                    "type": "STRING",
                    "enum": ["Y", "M", "D"]
                }
            }
        }
    },
    "required": ["is_supported"]
}


# ==================================================
# 1. AUTONOMOUS ANALYSIS PLANNER
# ==================================================

def validate_autonomous_plan(plan: dict, metadata: dict) -> dict:
    """
    Validate that autonomous plan adheres to allowed operations and existing columns.
    """
    if not isinstance(plan, dict) or "analyses" not in plan or not isinstance(plan["analyses"], list):
        return {"analyses": []}

    available_columns = set(metadata.get("columns", {}).keys())
    validated = []

    for analysis in plan["analyses"]:
        if not isinstance(analysis, dict):
            continue

        operation = analysis.get("operation")
        columns = analysis.get("columns")

        if operation not in ALLOWED_OPERATIONS:
            continue

        if not isinstance(columns, list) or not columns:
            continue

        if not all(col in available_columns for col in columns):
            continue

        validated.append({
            "operation": operation,
            "columns": columns
        })

    return {"analyses": validated}


import logging

logger = logging.getLogger(__name__)


def create_analysis_plan(metadata: dict, api_key: str = None, model: str = None) -> dict:
    """
    Ask Gemini to generate an autonomous analysis plan from statistical metadata.
    Returns empty plan gracefully if API is unavailable or returns invalid response.
    """
    try:
        client = get_gemini_client(api_key)
        model_name = model or DEFAULT_MODEL_NAME

        user_prompt = f"""
Here is the statistical evidence for an unknown CSV dataset.
Analyze the evidence and select only meaningful analyses.

DATASET EVIDENCE:
{json.dumps(metadata, indent=2, default=str)}
"""

        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=AUTONOMOUS_PLANNER_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=AUTONOMOUS_PLAN_SCHEMA,
                temperature=0.1,
                max_output_tokens=1000,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            )
        )

        plan = json.loads(response.text)
        return validate_autonomous_plan(plan, metadata)

    except Exception as e:
        logger.warning(f"Planner API unavailable or encountered an error: {e}", exc_info=True)
        return {"analyses": []}


# ==================================================
# 2. NATURAL LANGUAGE QUESTION PLANNER
# ==================================================

def plan_user_question(
    user_question: str,
    metadata: dict,
    api_key: str = None,
    model: str = None
) -> dict | None:
    """
    Translate a user's natural language question into a structured operation query.
    Returns None if the question cannot be mapped, lacks data evidence, or API fails.
    """
    try:
        client = get_gemini_client(api_key)
        model_name = model or DEFAULT_MODEL_NAME

        user_prompt = f"""
USER QUESTION:
"{user_question}"

AVAILABLE DATASET METADATA:
{json.dumps(metadata, indent=2, default=str)}

Map the question to a single supported operation with exact columns and parameters, or set is_supported: false if not possible.
"""

        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=QUESTION_PLANNER_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=QUESTION_PLAN_SCHEMA,
                temperature=0.0,
                max_output_tokens=500,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            )
        )

        plan = json.loads(response.text)

        # Strict Validation
        if not isinstance(plan, dict) or not plan.get("is_supported", False):
            return None

        operation = plan.get("operation")
        columns = plan.get("columns", [])
        parameters = plan.get("parameters", {})

        if operation not in ALLOWED_OPERATIONS:
            return None

        if not isinstance(columns, list) or len(columns) == 0:
            return None

        available_columns = set(metadata.get("columns", {}).keys())
        if not all(col in available_columns for col in columns):
            return None

        return {
            "operation": operation,
            "columns": columns,
            "parameters": parameters
        }

    except Exception as e:
        logger.warning(f"Question Planner encountered an error: {e}", exc_info=True)
        return None