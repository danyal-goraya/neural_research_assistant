"""
Planner Agent - Breaks user queries into subtasks.
Uses local HuggingFace LLM (no API required).
"""

from core.llm_client import generate_text


def run_planner(query: str, category: str) -> str:
    """
    Break a user query into 3-5 clear subtasks for the researcher.
    """
    prompt = f"""You are an expert Research Planner.

The user has submitted this query: "{query}"
Query category: {category}

Break this query into exactly 3 to 5 clear, numbered subtasks that a researcher should follow to answer it completely.
Be concise and specific. Return only the numbered list, nothing else."""

    try:
        result = generate_text(prompt, max_new_tokens=256)
        if result and len(result.strip()) > 5:
            return result
    except Exception as e:
        print(f"[Planner] LLM generation failed: {e}")

    # Fallback: generate a structured plan based on category
    fallback_plans = {
        "educational": f"1. Define the core concept mentioned in: {query}\n2. Explain how it works with key principles\n3. Provide real-world examples and applications\n4. Summarize the key takeaways",
        "comparison": f"1. Identify the items being compared in: {query}\n2. List key features and strengths of each\n3. Analyze differences and trade-offs\n4. Provide a recommendation based on use case",
        "coding": f"1. Understand the coding requirement: {query}\n2. Design the solution approach and algorithm\n3. Implement the code with best practices\n4. Add error handling and edge cases\n5. Provide usage examples",
        "research": f"1. Identify the core research topic in: {query}\n2. Gather relevant background information\n3. Analyze current state and recent developments\n4. Evaluate implications and future outlook\n5. Synthesize findings into a summary",
    }
    return fallback_plans.get(category, fallback_plans["research"])
