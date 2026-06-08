"""
Critic Agent - Reviews AI-generated answers for reliability.
Uses local HuggingFace LLM + ML hallucination detector (no API required).
"""

from core.llm_client import generate_text
from core.ml_models import detect_hallucination


def run_critic(query: str, answer: str) -> dict:
    """
    Evaluate the reliability of a generated answer using:
    1. ML hallucination detector (sklearn model)
    2. Local LLM for detailed verdict
    """
    # Run ML-based hallucination detection
    is_reliable, confidence = detect_hallucination(answer)
    reliability_label = "RELIABLE" if is_reliable else "UNRELIABLE"

    prompt = f"""You are a Quality Critic reviewing an AI-generated research answer.

User Query: "{query}"

Generated Answer:
{answer}

Hallucination Detection Result:
- Reliability Status: {reliability_label}
- Confidence Score: {confidence:.1f}%

Write a short critic verdict of 2 to 4 sentences stating reliability, confidence score, and overall quality."""

    try:
        verdict = generate_text(prompt, max_new_tokens=256)
        if verdict and len(verdict.strip()) > 10:
            return {
                "verdict": verdict,
                "is_reliable": is_reliable,
                "confidence": confidence,
                "reliability_label": reliability_label,
            }
    except Exception as e:
        print(f"[Critic] LLM generation failed: {e}")

    # Fallback verdict
    if is_reliable:
        fallback_verdict = (
            f"The generated answer has been assessed as {reliability_label} with a confidence "
            f"score of {confidence:.1f}%. The response appears to contain factually accurate "
            f"information that is consistent with known facts. The answer quality is acceptable "
            f"for the given query."
        )
    else:
        fallback_verdict = (
            f"The generated answer has been flagged as {reliability_label} with a confidence "
            f"score of {confidence:.1f}%. The response may contain inaccuracies or unsupported "
            f"claims. It is recommended to verify the information from authoritative sources "
            f"before relying on this answer."
        )

    return {
        "verdict": fallback_verdict,
        "is_reliable": is_reliable,
        "confidence": confidence,
        "reliability_label": reliability_label,
    }
