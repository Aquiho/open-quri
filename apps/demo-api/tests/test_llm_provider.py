"""LLM_PROVIDER ごとのチャットモデルと埋め込みの組み立てのテスト"""

import pytest
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIResponsesModel

from src.config import AgentSettings
from src.infrastructure.embeddings import (
    BEDROCK_EMBEDDING_MODEL,
    BedrockEmbedder,
    GeminiEmbedder,
    OpenAIEmbedder,
)
from src.infrastructure.llm_provider import create_llm_provider


class TestCreateLlmProvider:
    def test_BedrockでAWS_REGION未設定ならクライアントを作らずに失敗する(self) -> None:
        settings = AgentSettings(llm_provider="bedrock")

        with pytest.raises(RuntimeError, match="AWS_REGION"):
            create_llm_provider(settings)

    def test_OpenAIではOpenAIのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="openai", openai_api_key="sk-fake")
        )

        model = provider.create_chat_model("gpt-5.4")

        assert isinstance(model, OpenAIResponsesModel)
        assert model.model_name == "gpt-5.4"
        assert isinstance(provider.create_embedder(), OpenAIEmbedder)

    def test_GeminiではGeminiのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="gemini", gemini_api_key="gemini-fake")
        )

        model = provider.create_chat_model("gemini-3.5-flash-lite")

        assert isinstance(model, GoogleModel)
        assert model.model_name == "gemini-3.5-flash-lite"
        assert isinstance(provider.create_embedder(), GeminiEmbedder)

    def test_BedrockではBedrockのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="bedrock", aws_region="us-east-1")
        )

        model = provider.create_chat_model("amazon.nova-lite-v1:0")
        embedder = provider.create_embedder()

        assert isinstance(model, BedrockConverseModel)
        assert model.model_name == "amazon.nova-lite-v1:0"
        assert isinstance(embedder, BedrockEmbedder)
        assert embedder.model == BEDROCK_EMBEDDING_MODEL
