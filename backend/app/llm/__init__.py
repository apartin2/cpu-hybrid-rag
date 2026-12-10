from ..config import Settings
from .base import ImageAnalysis, LLMProvider


def build_llm(settings: Settings) -> LLMProvider | None:
    if settings.llm_provider == "gemini" and settings.gemini_api_key:
        from .gemini import GeminiProvider

        return GeminiProvider(settings.gemini_api_key, settings.gemini_model)
    # TODO: bedrock adapter (boto3 bedrock-runtime converse API) implementing LLMProvider
    return None


__all__ = ["ImageAnalysis", "LLMProvider", "build_llm"]
