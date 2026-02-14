"""Ollama image generation provider."""

from __future__ import annotations

import base64
import re
from io import BytesIO
from typing import Optional

import structlog
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

from paperbanana.providers.base import ImageGenProvider

logger = structlog.get_logger()


class OllamaImageGen(ImageGenProvider):
    """Image generation via Ollama.

    Primary path uses Ollama's OpenAI-compatible images endpoint.
    Fallback path uses `/api/generate` and parses base64 image content.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "x/z-image-turbo",
        api_key: Optional[str] = None,
    ):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._client = None

    @property
    def name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self):
        if self._client is None:
            import httpx

            headers = {}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"

            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers=headers,
                timeout=240.0,
            )
        return self._client

    def is_available(self) -> bool:
        return bool(self._base_url)

    def _decode_b64_image(self, b64_string: str) -> Image.Image:
        b64_string = b64_string.strip()
        if b64_string.startswith("data:image/"):
            b64_string = b64_string.split(",", 1)[1]
        return Image.open(BytesIO(base64.b64decode(b64_string))).convert("RGB")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=30))
    async def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        width: int = 1024,
        height: int = 1024,
        seed: Optional[int] = None,
    ) -> Image.Image:
        client = self._get_client()
        full_prompt = prompt
        if negative_prompt:
            full_prompt += f"\n\nAvoid: {negative_prompt}"

        # Primary path: OpenAI-compatible image generation route.
        payload = {
            "model": self._model,
            "prompt": full_prompt,
            "size": f"{width}x{height}",
            "n": 1,
            "response_format": "b64_json",
        }
        if seed is not None:
            payload["seed"] = seed

        response = await client.post("/v1/images/generations", json=payload)
        if response.status_code < 400:
            data = response.json()
            items = data.get("data", [])
            if items:
                b64 = items[0].get("b64_json")
                if b64:
                    return self._decode_b64_image(b64)
                url = items[0].get("url")
                if isinstance(url, str) and url.startswith("data:image/"):
                    return self._decode_b64_image(url)

        # Fallback path: text route that returns base64 image content.
        fallback_prompt = (
            f"{full_prompt}\n\n"
            "Return ONLY a base64-encoded PNG image. No markdown, no explanations."
        )
        fallback_payload = {
            "model": self._model,
            "prompt": fallback_prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
            },
        }
        if seed is not None:
            fallback_payload["options"]["seed"] = seed

        fallback = await client.post("/api/generate", json=fallback_payload)
        fallback.raise_for_status()
        result = fallback.json().get("response", "")

        match = re.search(r"(?:data:image/[^;]+;base64,)?([A-Za-z0-9+/=]{512,})", result)
        if match:
            return self._decode_b64_image(match.group(1))

        logger.error("No image data in Ollama response", model=self._model)
        raise ValueError(
            f"Ollama response for {self._model} did not contain decodable image data. "
            f"Content preview: {result[:200]}"
        )
