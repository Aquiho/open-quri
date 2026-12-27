"""Gemini の埋め込み（GeminiEmbedder）のテスト

google-genai の SDK はそのまま使い、HTTP だけを差し替えて、Gemini API に送る内容と
返ってきた埋め込みの扱いを確かめる。
"""

import json
from io import BytesIO
from unittest.mock import Mock

import httpx
import pytest
from google import genai
from google.genai import types

from src.infrastructure.embeddings import (
    BEDROCK_EMBEDDING_MODEL,
    GEMINI_EMBEDDING_MODEL,
    BedrockEmbedder,
    GeminiEmbedder,
)

_BATCH_EMBED_PATH = f"/v1beta/models/{GEMINI_EMBEDDING_MODEL.name}:batchEmbedContents"


class RecordingTransport(httpx.AsyncBaseTransport):
    """batchEmbedContents へのリクエストを記録し、入力と同じ数の埋め込みを返す"""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != _BATCH_EMBED_PATH:
            return httpx.Response(404, json={"error": {"code": 404, "message": "not found"}})
        self.requests.append(request)
        requests = json.loads(request.content)["requests"]
        embeddings = [{"values": [float(i), 0.5]} for i, _ in enumerate(requests)]
        return httpx.Response(200, json={"embeddings": embeddings})


def _client(transport: httpx.AsyncBaseTransport) -> genai.Client:
    return genai.Client(
        api_key="fake-gemini-key",
        http_options=types.HttpOptions(
            httpx_async_client=httpx.AsyncClient(transport=transport),
        ),
    )


def _sent_requests(transport: RecordingTransport) -> list[dict]:
    return [r for request in transport.requests for r in json.loads(request.content)["requests"]]


class TestGeminiEmbedder:
    async def test_質問は検索クエリ用として埋め込みモデルと次元数を指定して埋め込む(self) -> None:
        transport = RecordingTransport()
        embedder = GeminiEmbedder(_client(transport))

        vector = await embedder.embed("パーセプトロンとは")

        assert vector == [0.0, 0.5]
        (sent,) = _sent_requests(transport)
        assert sent["model"] == f"models/{GEMINI_EMBEDDING_MODEL.name}"
        assert sent["taskType"] == "RETRIEVAL_QUERY"
        assert sent["outputDimensionality"] == GEMINI_EMBEDDING_MODEL.dimensions

    async def test_教材のチャンクは検索対象の文書として入力順に埋め込む(self) -> None:
        transport = RecordingTransport()
        embedder = GeminiEmbedder(_client(transport))

        vectors = await embedder.embed_batch(["一つ目", "二つ目", "三つ目"])

        assert vectors == [[0.0, 0.5], [1.0, 0.5], [2.0, 0.5]]
        sent = _sent_requests(transport)
        assert [r["content"]["parts"][0]["text"] for r in sent] == ["一つ目", "二つ目", "三つ目"]
        assert {r["taskType"] for r in sent} == {"RETRIEVAL_DOCUMENT"}
        assert {r["outputDimensionality"] for r in sent} == {GEMINI_EMBEDDING_MODEL.dimensions}

    def test_埋め込みの種類はGeminiの埋め込みモデルである(self) -> None:
        embedder = GeminiEmbedder(_client(RecordingTransport()))

        assert embedder.model == GEMINI_EMBEDDING_MODEL
        assert GEMINI_EMBEDDING_MODEL.name == "gemini-embedding-001"


class TestBedrockEmbedder:
    async def test_質問をTitan埋め込みモデルと指定次元数で埋め込む(self) -> None:
        client = Mock()
        client.invoke_model.return_value = {
            "body": BytesIO(
                json.dumps({"embedding": [0.1] * BEDROCK_EMBEDDING_MODEL.dimensions}).encode()
            )
        }
        embedder = BedrockEmbedder(client=client)

        vector = await embedder.embed("パーセプトロンとは")

        assert vector == [0.1] * BEDROCK_EMBEDDING_MODEL.dimensions
        (call,) = client.invoke_model.call_args_list
        assert call.kwargs["modelId"] == BEDROCK_EMBEDDING_MODEL.name
        assert call.kwargs["contentType"] == "application/json"
        assert call.kwargs["accept"] == "application/json"
        request = json.loads(call.kwargs["body"])
        assert request == {
            "inputText": "パーセプトロンとは",
            "dimensions": BEDROCK_EMBEDDING_MODEL.dimensions,
            "normalize": True,
        }

    async def test_教材の複数チャンクは入力順で埋め込む(self) -> None:
        client = Mock()
        client.invoke_model.side_effect = [
            {
                "body": BytesIO(
                    json.dumps(
                        {"embedding": [float(i)] * BEDROCK_EMBEDDING_MODEL.dimensions}
                    ).encode()
                )
            }
            for i in range(3)
        ]
        embedder = BedrockEmbedder(client=client)

        vectors = await embedder.embed_batch(["一つ目", "二つ目", "三つ目"])

        assert vectors == [
            [float(i)] * BEDROCK_EMBEDDING_MODEL.dimensions for i in range(3)
        ]
        sent = [
            json.loads(call.kwargs["body"])["inputText"]
            for call in client.invoke_model.call_args_list
        ]
        assert sent == ["一つ目", "二つ目", "三つ目"]

    async def test_次元数が合わない埋め込み応答はエラーにする(self) -> None:
        client = Mock()
        client.invoke_model.return_value = {
            "body": BytesIO(json.dumps({"embedding": [0.1]}).encode())
        }
        embedder = BedrockEmbedder(client=client)

        with pytest.raises(ValueError, match="1024次元ベクトル"):
            await embedder.embed("質問")
