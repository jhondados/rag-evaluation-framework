"""Adapters that let RAGAS use Gemini through the Google Gen AI SDK."""
from __future__ import annotations

from typing import Any

from google.genai import types
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM


class GeminiJudge(InstructorBaseRagasLLM):
    """Gemini judge that returns validated structured output."""

    def __init__(self, client: Any, model: str):
        self.client = client
        self.model = model

    def _request(self, prompt: str, response_model: type) -> dict[str, Any]:
        config = types.GenerateContentConfig(
            temperature=0, response_mime_type="application/json", response_schema=response_model
        )
        return {"model": self.model, "contents": prompt, "config": config}

    @staticmethod
    def _parse(response: Any, response_model: type) -> Any:
        if not response.text:
            raise ValueError("The judge returned an empty response.")
        return response_model.model_validate_json(response.text)

    def generate(self, prompt: str, response_model: type) -> Any:
        response = self.client.models.generate_content(**self._request(prompt, response_model))
        return self._parse(response, response_model)

    async def agenerate(self, prompt: str, response_model: type) -> Any:
        response = await self.client.aio.models.generate_content(**self._request(prompt, response_model))
        return self._parse(response, response_model)


class GeminiEmbeddings(BaseRagasEmbedding):
    """Vertex AI embeddings for the answer relevancy metric."""

    def __init__(self, client: Any, model: str):
        super().__init__()
        self.client = client
        self.model = model

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        result = self.client.models.embed_content(model=self.model, contents=text)
        return list(result.embeddings[0].values)

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        result = await self.client.aio.models.embed_content(model=self.model, contents=text)
        return list(result.embeddings[0].values)
