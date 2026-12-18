"""Local Hugging Face LLM loader and CPU-safe inference helper."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional, Tuple

from config.settings import LLM_MAX_INPUT_TOKENS, LLM_MAX_NEW_TOKENS, LOCAL_LLM_MODEL_ID


@dataclass(frozen=True)
class LLMStatus:
    """Availability and runtime metadata for the local Generative AI model."""

    available: bool
    model_id: str
    device: str = "cpu"
    from_local_cache: bool = False
    error: Optional[str] = None


@lru_cache(maxsize=2)
def _load_model_cached(model_id: str, allow_download: bool) -> Tuple[Optional[Any], Optional[Any], LLMStatus]:
    """Load and cache the Hugging Face Seq2Seq tokenizer and model once per process."""
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        return (
            None,
            None,
            LLMStatus(
                available=False,
                model_id=model_id,
                error=f"Required GenAI dependencies missing: {exc}",
            ),
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    # First check local Hugging Face cache to avoid unnecessary network calls.
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id,
            local_files_only=True,
            low_cpu_mem_usage=True,
            dtype=dtype,
        )
        model.to(device)
        model.eval()
        return (
            tokenizer,
            model,
            LLMStatus(
                available=True,
                model_id=model_id,
                device=device,
                from_local_cache=True,
            ),
        )
    except Exception:
        if not allow_download:
            return (
                None,
                None,
                LLMStatus(
                    available=False,
                    model_id=model_id,
                    device=device,
                    from_local_cache=False,
                    error="Model is not cached locally and downloading is disabled.",
                ),
            )

    # Attempt download when not cached locally.
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id,
            low_cpu_mem_usage=True,
            dtype=dtype,
        )
        model.to(device)
        model.eval()
        return (
            tokenizer,
            model,
            LLMStatus(
                available=True,
                model_id=model_id,
                device=device,
                from_local_cache=False,
            ),
        )
    except Exception as exc:
        return (
            None,
            None,
            LLMStatus(
                available=False,
                model_id=model_id,
                device=device,
                from_local_cache=False,
                error=f"Failed to load local LLM '{model_id}': {exc}",
            ),
        )


def load_local_llm(
    model_id: str = LOCAL_LLM_MODEL_ID,
    allow_download: bool = True,
) -> Tuple[Optional[Any], Optional[Any], LLMStatus]:
    """Return cached (tokenizer, model, LLMStatus) for local inference."""
    return _load_model_cached(model_id, allow_download)


def clear_llm_cache() -> None:
    """Clear cached model and tokenizer from memory."""
    _load_model_cached.cache_clear()


def generate_with_local_llm(
    prompt: str,
    model_id: str = LOCAL_LLM_MODEL_ID,
    max_new_tokens: int = LLM_MAX_NEW_TOKENS,
    min_new_tokens: int = 18,
    allow_download: bool = True,
) -> Tuple[Optional[str], LLMStatus]:
    """Run CPU-safe local inference on a compact prompt, handling failures gracefully."""
    if not prompt or not prompt.strip():
        return None, LLMStatus(available=False, model_id=model_id, error="Empty prompt provided.")

    tokenizer, model, status = load_local_llm(model_id=model_id, allow_download=allow_download)
    if not status.available or tokenizer is None or model is None:
        return None, status

    try:
        import torch

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=LLM_MAX_INPUT_TOKENS,
        )
        inputs = {k: v.to(status.device) for k, v in inputs.items()}

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                min_new_tokens=min_new_tokens,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=2,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
            )

        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return decoded or None, status
    except Exception as exc:
        return (
            None,
            LLMStatus(
                available=False,
                model_id=model_id,
                device=status.device,
                from_local_cache=status.from_local_cache,
                error=f"Local LLM inference error: {exc}",
            ),
        )
