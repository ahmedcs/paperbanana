"""Tests for the provider registry."""

from __future__ import annotations

import pytest

from paperbanana.core.config import Settings
from paperbanana.providers.registry import ProviderRegistry


def test_create_gemini_vlm():
    """Test creating a Gemini VLM provider."""
    settings = Settings(
        vlm_provider="gemini",
        vlm_model="gemini-2.0-flash",
        google_api_key="test-key",
    )
    vlm = ProviderRegistry.create_vlm(settings)
    assert vlm.name == "gemini"
    assert vlm.model_name == "gemini-2.0-flash"


def test_create_ollama_vlm():
    """Test creating an Ollama VLM provider."""
    settings = Settings(
        vlm_provider="ollama",
        vlm_model="llama3.2-vision:11b",
        ollama_base_url="http://localhost:11434",
    )
    vlm = ProviderRegistry.create_vlm(settings)
    assert vlm.name == "ollama"
    assert vlm.model_name == "llama3.2-vision:11b"


def test_create_openai_vlm():
    """Test creating an OpenAI VLM provider."""
    settings = Settings(
        vlm_provider="openai",
        vlm_model="gpt-4.1-mini",
        openai_api_key="test-key",
    )
    vlm = ProviderRegistry.create_vlm(settings)
    assert vlm.name == "openai"
    assert vlm.model_name == "gpt-4.1-mini"


def test_create_google_imagen_gen():
    """Test creating a Google Imagen image gen provider."""
    settings = Settings(
        image_provider="google_imagen",
        google_api_key="test-key",
    )
    gen = ProviderRegistry.create_image_gen(settings)
    assert gen.name == "google_imagen"


def test_create_ollama_image_gen():
    """Test creating an Ollama image gen provider."""
    settings = Settings(
        image_provider="ollama",
        image_model="x/z-image-turbo",
        ollama_base_url="http://localhost:11434",
    )
    gen = ProviderRegistry.create_image_gen(settings)
    assert gen.name == "ollama"
    assert gen.model_name == "x/z-image-turbo"


def test_create_openai_image_gen():
    """Test creating an OpenAI image generation provider."""
    settings = Settings(
        image_provider="openai_image",
        image_model="gpt-image-1",
        openai_api_key="test-key",
    )
    gen = ProviderRegistry.create_image_gen(settings)
    assert gen.name == "openai_image"
    assert gen.model_name == "gpt-image-1"


def test_unknown_vlm_provider_raises():
    """Test that unknown VLM provider raises ValueError."""
    settings = Settings(vlm_provider="nonexistent")
    with pytest.raises(ValueError, match="Unknown VLM provider"):
        ProviderRegistry.create_vlm(settings)


def test_unknown_image_provider_raises():
    """Test that unknown image provider raises ValueError."""
    settings = Settings(image_provider="nonexistent")
    with pytest.raises(ValueError, match="Unknown image provider"):
        ProviderRegistry.create_image_gen(settings)
