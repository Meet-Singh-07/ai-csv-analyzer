import os
import json
import logging
import pandas as pd
from google.genai import types

from src.planner import get_gemini_client, DEFAULT_MODEL_NAME


UNMAPPABLE_FALLBACK = "I couldn't map that question to a supported analysis."

logger = logging.getLogger(__name__)


EXPLAINER_SYSTEM_INSTRUCTION = """
You are a factual, concise data explanation engine.
Explain the provided Python calculation result in plain English, directly answering the user's question.

CRITICAL RULES:
1. Base your explanation ONLY on the provided calculated numbers and summary facts.
2. Never calculate new numbers, never extrapolate, and never invent values.
3. Keep the explanation strictly 1 to 2 sentences long.
4. Mention the exact numbers or category names directly from the result.
"""


def format_deterministic_fallback(calculated_result: dict) -> str:
    """
    Format a clean 1-sentence explanation directly from calculated summary facts.
    Used when the Gemini API is offline, unconfigured, or encounters an error.
    """
    if not isinstance(calculated_result, dict) or calculated_result.get("status") != "success":
        return UNMAPPABLE_FALLBACK

    operation = calculated_result.get("operation")
    facts = calculated_result.get("summary_facts", {})

    if operation == "groupby_aggregate":
        target = facts.get("target_column")
        group = facts.get("group_column")
        highest = facts.get("highest_group")
        val = facts.get("highest_value")
        agg = facts.get("aggregation", "aggregate")
        if highest is not None and val is not None:
            return f"The {highest} {group} has the highest {agg} {target} at {val}."

    elif operation == "top_n":
        entity = facts.get("entity_column")
        metric = facts.get("metric_column")
        rank_1 = facts.get("rank_1_entity")
        val = facts.get("rank_1_value")
        if rank_1 is not None and val is not None:
            return f"{rank_1} ranks highest for {entity} with a {metric} of {val}."

    elif operation == "numeric_summary":
        col = facts.get("target_column")
        mean_val = facts.get("mean_value")
        min_val = facts.get("min_value")
        max_val = facts.get("max_value")
        if mean_val is not None:
            return f"The average {col} is {mean_val}, ranging from {min_val} to {max_val}."

    elif operation == "categorical_distribution":
        col = facts.get("target_column")
        most_common = facts.get("most_common_category")
        pct = facts.get("most_common_percentage")
        count = facts.get("most_common_count")
        if most_common is not None:
            return f"The most frequent {col} is '{most_common}' with {count} records ({pct}%)."

    elif operation == "time_record_count":
        col = facts.get("date_column")
        earliest = facts.get("earliest_date")
        latest = facts.get("latest_date")
        peak = facts.get("peak_period")
        peak_cnt = facts.get("peak_count")
        if earliest and latest:
            return f"Records in {col} span from {earliest} to {latest}, peaking in {peak} with {peak_cnt} records."

    elif operation == "year_distribution":
        col = facts.get("year_column")
        min_y = facts.get("min_year")
        max_y = facts.get("max_year")
        mode_y = facts.get("most_frequent_year")
        if min_y and max_y:
            return f"Records span from {min_y} to {max_y}, with {mode_y} having the highest frequency."

    elif operation == "text_statistics":
        col = facts.get("text_column")
        avg_chars = facts.get("average_characters")
        avg_words = facts.get("average_words")
        if avg_chars is not None:
            return f"Text in '{col}' averages {avg_chars} characters ({avg_words} words) per entry."

    # Generic fallback if specific structure is unhandled
    data = calculated_result.get("data")
    if data:
        return f"Calculated result: {json.dumps(data, default=str)}"

    return UNMAPPABLE_FALLBACK


def explain_result(
    user_question: str,
    calculated_result: dict = None,
    plan: dict = None,
    execution_result: dict = None,
    api_key: str = None,
    model: str = None
) -> str:
    """
    Explain a Python-calculated result in plain English (1–2 sentences).
    Only sends calculated results and summary facts to Gemini (never the full CSV).
    Gracefully falls back to deterministic explanation if Gemini fails.
    """
    result = calculated_result or execution_result
    if not isinstance(result, dict) or result.get("status") != "success":
        return UNMAPPABLE_FALLBACK

    operation = result.get("operation") or (plan.get("operation") if isinstance(plan, dict) else "analysis")
    columns = result.get("columns", []) or (plan.get("columns", []) if isinstance(plan, dict) else [])
    data = result.get("data")
    summary_facts = result.get("summary_facts", {})

    # Prepare compact payload (never the entire CSV)
    user_prompt = f"""
USER QUESTION:
"{user_question}"

OPERATION EXECUTED:
{operation} on column(s): {columns}

ACTUAL CALCULATED RESULT:
{json.dumps(data, indent=2, default=str)}

SUMMARY FACTS:
{json.dumps(summary_facts, indent=2, default=str)}

Explain this result in 1 to 2 sentences directly answering the user's question using the exact calculated numbers.
"""

    try:
        client = get_gemini_client(api_key)
        model_name = model or DEFAULT_MODEL_NAME

        response = client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=EXPLAINER_SYSTEM_INSTRUCTION,
                temperature=0.1,
                max_output_tokens=200,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            )
        )

        if response and response.text:
            return response.text.strip()
        else:
            return format_deterministic_fallback(calculated_result)

    except Exception as e:
        logger.warning(f"Gemini explanation error: {e}. Falling back to deterministic summary.")
        return format_deterministic_fallback(calculated_result)


# Backward compatibility alias
explain_question_answer = explain_result


def answer_dataset_question(
    df: pd.DataFrame,
    profile: dict,
    user_question: str,
    api_key: str = None,
    model: str = None
) -> dict:
    """
    End-to-end question answering pipeline:
    User Question -> Gemini Planner -> Schema Validation -> Safe Executor -> Grounded Explanation.
    """
    from src.profiler import create_llm_metadata
    from src.planner import plan_user_question
    from src.executor import execute_analysis_item

    metadata = create_llm_metadata(df, profile)

    try:
        plan = plan_user_question(user_question, metadata, api_key=api_key, model=model)
    except Exception:
        plan = None

    if plan is None:
        return {
            "question": user_question,
            "is_supported": False,
            "plan": None,
            "execution_result": None,
            "answer": UNMAPPABLE_FALLBACK
        }

    execution_result = execute_analysis_item(df, plan)

    if execution_result.get("status") != "success":
        return {
            "question": user_question,
            "is_supported": False,
            "plan": plan,
            "execution_result": execution_result,
            "answer": UNMAPPABLE_FALLBACK
        }

    explanation = explain_result(
        user_question=user_question,
        calculated_result=execution_result,
        api_key=api_key,
        model=model
    )

    return {
        "question": user_question,
        "is_supported": True,
        "plan": plan,
        "execution_result": execution_result,
        "answer": explanation
    }
