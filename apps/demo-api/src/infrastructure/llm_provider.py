"""LLM_PROVIDER ごとのチャットモデルと埋め込みの組み立て

OpenAI と Gemini はそれぞれの API キー、Bedrock は AWS SDK の認証情報を使う。
"""

from typing import Protocol

import boto3
from google import genai
from pydantic_ai.models import Model
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.bedrock import BedrockProvider
from pydantic_ai.providers.google import GoogleProvider
from quri_chat_core.domain.model_policy import ModelPolicy
from quri_chat_core.infrastructure.agent_factory import create_openai_model
from quri_chat_core.infrastructure.config import OpenAICredentials, build_async_openai_client

from src.config import AgentSettings
from src.infrastructure.embeddings import BedrockEmbedder, Embedder, GeminiEmbedder, OpenAIEmbedder


class LlmProvider(Protocol):
    """チャット応答のモデルと質問の埋め込みを、同じ提供元から作る"""

    def create_chat_model(self, model_name: str) -> Model:
        """ANSWER_AGENT_MODEL_NAME のモデルを作る"""
        ...

    def create_embedder(self) -> Embedder:
        """検索と索引づくりに使う埋め込みを作る"""
        ...


class OpenAILlmProvider:
    """OpenAI API で応答と埋め込みを作る"""

    def __init__(self, api_key: str):
        self._creds = OpenAICredentials(api_key=api_key)

    def create_chat_model(self, model_name: str) -> Model:
        return create_openai_model(ModelPolicy(answer_agent_model_name=model_name), self._creds)

    def create_embedder(self) -> Embedder:
        return OpenAIEmbedder(client=build_async_openai_client(self._creds))


class GeminiLlmProvider:
    """Gemini API（Google AI Studio のキー）で応答と埋め込みを作る"""

    def __init__(self, client: genai.Client):
        self._client = client

    def create_chat_model(self, model_name: str) -> Model:
        return GoogleModel(model_name, provider=GoogleProvider(client=self._client))

    def create_embedder(self) -> Embedder:
        return GeminiEmbedder(self._client)

class BedrockLlmProvider:
    """AWS SDK の認証情報で Bedrock のチャット応答と埋め込みを作る"""

    def __init__(self, region_name: str):
        session = boto3.Session(region_name=region_name)
        self._client = session.client("bedrock-runtime")

    def create_chat_model(self, model_name: str) -> Model:
        return BedrockConverseModel(
            model_name,
            provider=BedrockProvider(bedrock_client=self._client),
        )

    def create_embedder(self) -> Embedder:
        return BedrockEmbedder(client=self._client)

def create_llm_provider(settings: AgentSettings) -> LlmProvider:
    """LLM_PROVIDER に応じた LlmProvider を作る。

    Raises:
        RuntimeError: OpenAI / Gemini の API キーが未設定の場合
    """
    match settings.llm_provider:
        case "openai":
            return OpenAILlmProvider(settings.require_api_key())
        case "gemini":
            return GeminiLlmProvider(genai.Client(api_key=settings.require_api_key()))
        case "bedrock":
            return BedrockLlmProvider(region_name=settings.require_aws_region())
