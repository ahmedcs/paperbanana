"""Ollama VLM provider using the local Ollama HTTP API."""

from __future__ import annotations

from typing import Optional

import structlog
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

from paperbanana.core.utils import image_to_base64
from paperbanana.providers.base import VLMProvider

logger = structlog.get_logger()


class OllamaVLM(VLMProvider):
    """VLM provider backed by Ollama's `/api/chat` endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2-vision:11b",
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
                timeout=180.0,
            )
        return self._client

    def is_available(self) -> bool:
        return bool(self._base_url)

    def _raise_http_error_with_body(self, response, endpoint: str) -> None:
        """Raise a richer error that includes server response content."""
        if response.status_code < 400:
            return
        preview = response.text[:500] if getattr(response, "text", None) else ""
        raise ValueError(
            f"Ollama request failed at {endpoint} with HTTP {response.status_code}. "
            f"Response: {preview}"
        )

    def _merge_images(self, images: list[Image.Image]) -> Image.Image:
        """Merge multiple images into one horizontal strip for single-image models."""
        normalized = [img.convert("RGB") for img in images]
        max_h = max(img.height for img in normalized)

        resized = []
        for img in normalized:
            if img.height == max_h:
                resized.append(img)
                continue
            new_w = max(1, int(img.width * (max_h / img.height)))
            resized.append(img.resize((new_w, max_h)))

        total_w = sum(img.width for img in resized)
        canvas = Image.new("RGB", (total_w, max_h), color=(255, 255, 255))
        x = 0
        for img in resized:
            canvas.paste(img, (x, 0))
            x += img.width
        return canvas

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=20))
    async def generate(
        self,
        prompt: str,
        images: Optional[list[Image.Image]] = None,
        system_prompt: Optional[str] = None,
        temperature: float = 1.0,
        max_tokens: int = 4096,
        response_format: Optional[str] = None,
    ) -> str:
        client = self._get_client()

        processed_prompt = prompt
        processed_images = images
        if images and len(images) > 1:
            processed_prompt = (
                "The attached image is a horizontal composite of multiple panels "
                "ordered left-to-right. " + prompt
            )
            processed_images = [self._merge_images(images)]

        # Native Ollama payload (/api/chat)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_message = {"role": "user", "content": processed_prompt}
        if processed_images:
            user_message["images"] = [image_to_base64(img) for img in processed_images]
        messages.append(user_message)

        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        if response_format == "json":
            payload["format"] = "json"

        response = await client.post("/api/chat", json=payload)
        if response.status_code != 404:
            self._raise_http_error_with_body(response, "/api/chat")
            data = response.json()

            text = data.get("message", {}).get("content", "")
            logger.debug("Ollama response (native)", model=self._model)
            return text

        # Fallback for OpenAI-compatible servers (/v1/chat/completions)
        oa_messages = []
        if system_prompt:
            oa_messages.append({"role": "system", "content": system_prompt})

        oa_content = []
        if processed_images:
            for img in processed_images:
                b64 = image_to_base64(img)
                oa_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                )
        oa_content.append({"type": "text", "text": processed_prompt})
        oa_messages.append({"role": "user", "content": oa_content})

        oa_payload = {
            "model": self._model,
            "messages": oa_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format == "json":
            oa_payload["response_format"] = {"type": "json_object"}

        oa_response = await client.post("/v1/chat/completions", json=oa_payload)
        if oa_response.status_code == 404:
            raise ValueError(
                "Neither /api/chat nor /v1/chat/completions is available at "
                f"{self._base_url}. Ensure Ollama is running (`ollama serve`) and "
                "OLLAMA_BASE_URL points to the correct server."
            )
        self._raise_http_error_with_body(oa_response, "/v1/chat/completions")
        oa_data = oa_response.json()

        text = oa_data.get("choices", [{}])[0].get("message", {}).get("content", "")
        logger.debug("Ollama response (openai-compatible)", model=self._model)
        return text
