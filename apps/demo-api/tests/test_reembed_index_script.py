"""既存索引の再埋め込みCLIのテスト"""

import asyncio
from pathlib import Path

import pytest

import scripts.reembed_index as reembed_index_script
from src.infrastructure.embeddings import BEDROCK_EMBEDDING_MODEL, GEMINI_EMBEDDING_MODEL
from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import connect_index, get_index_meta
from tests.conftest import FakeEmbedder


class StaticProvider:
    def __init__(self, embedder: FakeEmbedder):
        self._embedder = embedder

    def create_embedder(self) -> FakeEmbedder:
        return self._embedder


class TestReembedIndexScript:
    def test_既存索引を指定した埋め込みモデルへ変換する(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        materials_dir: Path,
        tmp_path: Path,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        for name in ("LLM_PROVIDER", "AWS_REGION", "OPENAI_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        source_path = tmp_path / "source.sqlite"
        output_path = tmp_path / "bedrock.sqlite"
        asyncio.run(build_index(materials_dir, source_path, FakeEmbedder(GEMINI_EMBEDDING_MODEL)))
        embedder = FakeEmbedder(BEDROCK_EMBEDDING_MODEL)
        monkeypatch.setattr(
            reembed_index_script,
            "create_llm_provider",
            lambda _: StaticProvider(embedder),
        )

        exit_code = reembed_index_script.main(
            ["--input", str(source_path), "--output", str(output_path)]
        )

        assert exit_code == 0
        conn = connect_index(output_path)
        try:
            assert get_index_meta(conn, "embedding_model") == BEDROCK_EMBEDDING_MODEL.name
        finally:
            conn.close()
        assert BEDROCK_EMBEDDING_MODEL.name in capsys.readouterr().out

    def test_入力索引がなければ説明して失敗する(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        for name in ("LLM_PROVIDER", "AWS_REGION", "OPENAI_API_KEY", "GEMINI_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        embedder = FakeEmbedder(BEDROCK_EMBEDDING_MODEL)
        monkeypatch.setattr(
            reembed_index_script,
            "create_llm_provider",
            lambda _: StaticProvider(embedder),
        )
        output_path = tmp_path / "bedrock.sqlite"

        exit_code = reembed_index_script.main(
            ["--input", str(tmp_path / "missing.sqlite"), "--output", str(output_path)]
        )

        assert exit_code == 1
        assert "入力索引が見つかりません" in capsys.readouterr().err
        assert not output_path.exists()
