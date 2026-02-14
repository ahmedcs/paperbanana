"""OpenAI image generation provider via the Images API."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Optional

import structlog
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

from paperbanana.providers.base import ImageGenProvider

logger = structlog.get_logger()


class OpenAIImageGen(ImageGenProvider):
    """Image generation provider backed by OpenAI's images endpoint."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-image-1",
        base_url: str = "https://api.openai.com/v1",
    ):
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._client = None

    @property
    def name(self) -> str:
        return "openai_image"

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self):
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                timeout=180.0,
            )
        return self._client

    def is_available(self) -> bool:
        return self._api_key is not None

    def _closest_size(self, width: int, height: int) -> str:
        if width >= height * 1.3:
            return "1536x1024"
        if height >= width * 1.3:
            return "1024x1536"
        return "1024x1024"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=30))
    async def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        width: int = 1024,
        height: int = 1024,
        seed: Optional[int] = None,
    ) -> Image.Image:
        del seed  # OpenAI image API does not currently expose deterministic seed.
        client = self._get_client()

        full_prompt = prompt
        if negative_prompt:
            full_prompt += f"\n\nAvoid: {negative_prompt}"

        payload = {
            "model": self._model,
            "prompt": full_prompt,
            "size": self._closest_size(width, height),
        }

        response = await client.post("/images/generations", json=payload)
        if response.status_code >= 400:
            raise ValueError(
                f"OpenAI image request failed with HTTP {response.status_code}. "
                f"Response: {response.text[:500]}"
            )

        data = response.json()
        items = data.get("data", [])
        if not items:
            raise ValueError("OpenAI image response did not contain data entries.")

        b64_json = items[0].get("b64_json")
        if not b64_json:
            raise ValueError("OpenAI image response did not contain b64_json.")

        image_bytes = base64.b64decode(b64_json)
        return Image.open(BytesIO(image_bytes)).convert("RGB")
