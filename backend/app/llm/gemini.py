import asyncio
import json

from google import genai
from google.genai import types

from .base import ImageAnalysis

IMAGE_PROMPT = (
    "Analyze this image from a document. Respond with JSON only: "
    '{"caption": "<one-sentence description>", '
    '"text": "<all legible text, or data from a chart/table, as plain text>", '
    '"tags": ["<3-8 short topical tags>"]}'
)


class GeminiProvider:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    async def analyze_image(self, data: bytes, mime_type: str) -> ImageAnalysis:
        def _call() -> str:
            resp = self._client.models.generate_content(
                model=self._model,
                contents=[types.Part.from_bytes(data=data, mime_type=mime_type), IMAGE_PROMPT],
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            return resp.text or "{}"

        raw = await asyncio.to_thread(_call)
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return ImageAnalysis(text=raw)
        return ImageAnalysis(
            caption=str(obj.get("caption", "")),
            text=str(obj.get("text", "")),
            tags=[str(t) for t in obj.get("tags", [])],
        )

    async def generate(self, prompt: str) -> str:
        def _call() -> str:
            resp = self._client.models.generate_content(model=self._model, contents=prompt)
            return resp.text or ""

        return await asyncio.to_thread(_call)
