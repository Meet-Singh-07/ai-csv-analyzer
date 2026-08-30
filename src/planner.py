import json
import os

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel


# ==================================================
# LOAD ENVIRONMENT
# ==================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found in .env"
    )


# ==================================================
# GEMINI CLIENT
# ==================================================

client = genai.Client(
    api_key=api_key
)


# ==================================================
# ANALYSIS PLAN SCHEMA
# ==================================================

class Analysis(BaseModel):

    operation: str

    columns: list[str]


class AnalysisPlan(BaseModel):

    analyses: list[Analysis]


# ==================================================
# SYSTEM INSTRUCTIONS
# ==================================================

SYSTEM_PROMPT = """
You are an intelligent data analysis planner.

Your job is to inspect dataset metadata and decide
which analytical operations are useful.

You do NOT receive the complete dataset.

You MUST NOT generate Python code.

You MUST NOT invent column names.

You MUST return ONLY JSON matching the provided schema.

Supported operations:

- numeric_summary
- categorical_distribution
- year_distribution
- time_record_count
- numeric_time_trend
- correlation
- text_statistics
- measurement_statistics

Rules:

1. Do not analyze identifier-like columns as normal categories.

2. Do not create charts for extremely high-cardinality columns.

3. Do not treat year columns as ordinary numeric measurements.

4. Use date columns for time-based analysis.

5. If a date exists but there is no useful numeric measurement,
   use time_record_count.

6. Do not use a date column against a year column
   as a numeric trend.

7. Text columns should use text_statistics.

8. Measurement-like columns should use
   measurement_statistics.

9. Only choose supported operations.

10. Only use columns that exist in the metadata.

11. Prefer useful, non-redundant analyses.

12. Do not attempt to analyze every column.
"""


# ==================================================
# CREATE ANALYSIS PLAN
# ==================================================

def create_analysis_plan(metadata):

    prompt = f"""
{SYSTEM_PROMPT}

Here is the dataset metadata:

{json.dumps(
    metadata,
    indent=2,
    default=str
)}

Create a useful automatic analysis plan.
"""


    interaction = client.interactions.create(

        model="gemini-3.5-flash",

        input=prompt,

        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": AnalysisPlan.model_json_schema()
        }
    )


    if not interaction.output_text:

        raise ValueError(
            "Gemini returned an empty response."
        )


    plan = AnalysisPlan.model_validate_json(
        interaction.output_text
    )


    return plan