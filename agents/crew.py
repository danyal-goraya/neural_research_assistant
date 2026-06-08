"""
Multi-Agent Pipeline Orchestrator.
Coordinates: Planner → Researcher → Answer Generator → Critic
All running locally with no external API dependencies.
"""

from agents.planner import run_planner
from agents.researcher import run_researcher
from agents.critic import run_critic
from core.llm_client import generate_response


def run_pipeline(query: str, category: str) -> dict:
    """
    Full multi-agent pipeline:
    1. Planner breaks query into subtasks
    2. Researcher retrieves context from knowledge base
    3. Local LLM generates answer from context
    4. Critic reviews answer for reliability
    """

    print("[Pipeline] Running Planner Agent...")
    plan = run_planner(query, category)

    print("[Pipeline] Running Researcher Agent...")
    research_summary, raw_context = run_researcher(query, plan)

    print("[Pipeline] Generating answer with Local LLM...")
    final_answer = generate_response(
        query=query,
        context=research_summary,
        category=category
    )

    print("[Pipeline] Running Critic Agent...")
    critic_result = run_critic(query, final_answer)

    return {
        "query": query,
        "category": category,
        "plan": plan,
        "context": raw_context,
        "research_summary": research_summary,
        "final_answer": final_answer,
        "verdict": critic_result["verdict"],
        "is_reliable": critic_result["is_reliable"],
        "reliability_confidence": critic_result["confidence"],
        "reliability_label": critic_result["reliability_label"],
    }