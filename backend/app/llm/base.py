from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ImageAnalysis:
    caption: str = ""
    text: str = ""
    tags: list[str] = field(default_factory=list)


class LLMProvider(Protocol):
    """Provider-agnostic interface. Implement for Gemini, Bedrock, OpenAI, local, etc."""

    async def analyze_image(self, data: bytes, mime_type: str) -> ImageAnalysis: ...

    async def generate(self, prompt: str) -> str: ...
