"""
Local LLM Client using HuggingFace Transformers (flan-t5-base).
Replaces all Google Gemini API calls - runs 100% offline.
"""

from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import os

# Global model and tokenizer
_model = None
_tokenizer = None

MODEL_NAME = "google/flan-t5-base"


def get_model():
    """Lazy-load the T5 model and tokenizer (downloads once, then cached)."""
    global _model, _tokenizer

    if _model is None:
        print(f"[LLM] Loading local model: {MODEL_NAME} ...")
        cache_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "model_cache"
        )
        os.makedirs(cache_dir, exist_ok=True)

        _tokenizer = T5Tokenizer.from_pretrained(
            MODEL_NAME,
            cache_dir=cache_dir,
            legacy=False
        )
        _model = T5ForConditionalGeneration.from_pretrained(
            MODEL_NAME,
            cache_dir=cache_dir
        )
        _model.eval()
        print(f"[LLM] Model loaded successfully (device: cpu)")

    return _model, _tokenizer


def generate_text(prompt: str, max_new_tokens: int = 512, temperature: float = 0.7) -> str:
    """
    Generate text using the local flan-t5-base model.
    Works as a drop-in replacement for Gemini API calls.
    """
    model, tokenizer = get_model()

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True,
        padding=True
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            top_k=50,
            num_beams=1,
            repetition_penalty=1.2,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.strip()


def generate_response(query: str, context: str, category: str) -> str:
    """
    Generate a comprehensive research answer.
    Main entry point used by the agent pipeline.
    """
    prompt = f"""You are an expert research assistant. Answer the following query comprehensively using the provided context.

Category: {category}
Query: {query}

Context from knowledge base:
{context}

Provide a detailed, accurate, and well-structured answer. Include key facts, explanations, and relevant details. Be thorough but concise."""

    return generate_text(prompt, max_new_tokens=512)
