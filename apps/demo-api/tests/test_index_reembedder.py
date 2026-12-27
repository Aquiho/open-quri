"""既存SQLite索引の埋め込みを作り直す処理のテスト"""

from pathlib import Path

import pytest

from src.infrastructure.embeddings import (
    BEDROCK_EMBEDDING_MODEL,
    GEMINI_EMBEDDING_MODEL,
)
from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import connect_index, get_index_meta
from src.infrastructure.index_reembedder import reembed_index
from src.infrastructure.retrieval.sqlite_retriever import _blob_to_embedding
from tests.conftest import FakeEmbedder


async def _build_gemini_index(materials_dir: Path, index_path: Path) -> None:
    await build_index(materials_dir, index_path, FakeEmbedder(GEMINI_EMBEDDING_MODEL))


class WrongDimensionEmbedder:
    model = BEDROCK_EMBEDDING_MODEL

    async def embed(self, text: str) -> list[float]:
        (vector,) = await self.embed_batch([text])
        return vector

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * (self.model.dimensions - 1) for _ in texts]


class TestReembedIndex:
    async def test_既存索引のチャンクをBedrockモデルで再埋め込みし元索引を保持する(
        self, materials_dir: Path, tmp_path: Path
    ) -> None:
        source_path = tmp_path / "source.sqlite"
        output_path = tmp_path / "bedrock.sqlite"
        await _build_gemini_index(materials_dir, source_path)
        embedder = FakeEmbedder(BEDROCK_EMBEDDING_MODEL)

        summary = await reembed_index(source_path, output_path, embedder)

        source = connect_index(source_path)
        output = connect_index(output_path)
        try:
            assert summary == source.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            assert get_index_meta(source, "embedding_model") == GEMINI_EMBEDDING_MODEL.name
            assert get_index_meta(output, "embedding_model") == BEDROCK_EMBEDDING_MODEL.name
            assert get_index_meta(output, "embedding_dimensions") == str(
                BEDROCK_EMBEDDING_MODEL.dimensions
            )
            source_chunks = source.execute(
                "SELECT id, chunk_text FROM chunks ORDER BY id"
            ).fetchall()
            output_chunks = output.execute(
                "SELECT id, chunk_text, embedding FROM chunks ORDER BY id"
            ).fetchall()
            assert [(row["id"], row["chunk_text"]) for row in output_chunks] == [
                (row["id"], row["chunk_text"]) for row in source_chunks
            ]
            assert all(
                len(_blob_to_embedding(row["embedding"])) == BEDROCK_EMBEDDING_MODEL.dimensions
                for row in output_chunks
            )
            for table in ("courses", "lectures", "materials", "blocks"):
                assert (
                    source.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                    == output.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                )
        finally:
            source.close()
            output.close()

    async def test_出力先が既にある場合は上書きしない(
        self, materials_dir: Path, tmp_path: Path
    ) -> None:
        source_path = tmp_path / "source.sqlite"
        output_path = tmp_path / "existing.sqlite"
        await _build_gemini_index(materials_dir, source_path)
        output_path.write_bytes(b"keep")

        with pytest.raises(FileExistsError):
            await reembed_index(source_path, output_path, FakeEmbedder(BEDROCK_EMBEDDING_MODEL))

        assert output_path.read_bytes() == b"keep"

    async def test_入力と出力に同じファイルを指定できない(
        self, materials_dir: Path, tmp_path: Path
    ) -> None:
        source_path = tmp_path / "source.sqlite"
        await _build_gemini_index(materials_dir, source_path)

        with pytest.raises(ValueError, match="別のファイル"):
            await reembed_index(source_path, source_path, FakeEmbedder(BEDROCK_EMBEDDING_MODEL))

    async def test_埋め込み応答の次元数が違う場合は出力索引を作らない(
        self, materials_dir: Path, tmp_path: Path
    ) -> None:
        source_path = tmp_path / "source.sqlite"
        output_path = tmp_path / "bedrock.sqlite"
        await _build_gemini_index(materials_dir, source_path)

        with pytest.raises(ValueError, match="応答次元数"):
            await reembed_index(source_path, output_path, WrongDimensionEmbedder())

        assert not output_path.exists()
