"""
Researcher Agent - Retrieves context from knowledge base and summarizes.
Uses local HuggingFace LLM (no API required).
"""

from core.llm_client import generate_text
from core.vectorstore import search_knowledge_base


def run_researcher(query: str, plan: str):
    """
    Search the knowledge base for relevant documents and summarize findings.
    Returns (summary, raw_context).
    """
    # Retrieve documents from ChromaDB vector store
    retrieved_docs = search_knowledge_base(query)
    context_text = "\n\n".join(retrieved_docs) if retrieved_docs else "No relevant documents found."

    prompt = f"""You are a Research Specialist.

User Query: "{query}"

Research Plan:
{plan}

Retrieved Context from Knowledge Base:
{context_text}

Summarize the most relevant information that directly answers the user query.
Be factual, clear, and concise."""

    try:
        result = generate_text(prompt, max_new_tokens=512)
        if result and len(result.strip()) > 10:
            return result, context_text
    except Exception as e:
        print(f"[Researcher] LLM generation failed: {e}")

    # Fallback: return the raw context as summary
    if retrieved_docs:
        summary = "Based on the knowledge base, here are the key findings:\n\n"
        for i, doc in enumerate(retrieved_docs, 1):
            summary += f"{i}. {doc[:200]}...\n\n" if len(doc) > 200 else f"{i}. {doc}\n\n"
        return summary.strip(), context_text
    else:
        return "No relevant information was found in the knowledge base for this query.", context_text
