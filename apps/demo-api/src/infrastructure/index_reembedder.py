"""既存SQLite索引のチャンクを別の埋め込みモデルで再埋め込みする"""

import os
import sqlite3
import tempfile
from pathlib import Path

from src.infrastructure.embeddings import Embedder
from src.infrastructure.index_db import connect_index
from src.infrastructure.retrieval.sqlite_retriever import _embedding_to_blob

_EMBED_BATCH_SIZE = 100


async def reembed_index(input_path: Path, output_path: Path, embedder: Embedder) -> int:
    """既存索引のチャンクを再埋め込みし、別のSQLiteファイルに保存する。

    入力索引は変更せず、出力先が既にある場合は上書きしない。
    """
    input_path = input_path.resolve()
    output_path = output_path.resolve()
    if input_path == output_path:
        raise ValueError("入力と出力には別のファイルを指定してください")
    if not input_path.is_file():
        raise FileNotFoundError(f"入力索引が見つかりません: {input_path}")
    if output_path.exists():
        raise FileExistsError(f"出力先が既に存在します: {output_path}")

    validated = connect_index(input_path)
    validated.close()

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        source = sqlite3.connect(input_path)
        output = sqlite3.connect(temporary_path)
        try:
            source.backup(output)
            output.row_factory = sqlite3.Row
            chunks = output.execute("SELECT id, chunk_text FROM chunks ORDER BY id").fetchall()
            output.execute("BEGIN")

            for batch_start in range(0, len(chunks), _EMBED_BATCH_SIZE):
                batch = chunks[batch_start : batch_start + _EMBED_BATCH_SIZE]
                embeddings = await embedder.embed_batch([row["chunk_text"] for row in batch])
                if len(embeddings) != len(batch):
                    raise ValueError(
                        "埋め込みモデルの応答件数がチャンク数と一致しません: "
                        f"{len(embeddings)} != {len(batch)}"
                    )

                for row, embedding in zip(batch, embeddings, strict=True):
                    if len(embedding) != embedder.model.dimensions:
                        raise ValueError(
                            "埋め込みモデルの応答次元数が設定と一致しません: "
                            f"{len(embedding)} != {embedder.model.dimensions}"
                        )
                    output.execute(
                        "UPDATE chunks SET embedding = ? WHERE id = ?",
                        (_embedding_to_blob(embedding), row["id"]),
                    )

            for value, key in (
                (embedder.model.name, "embedding_model"),
                (str(embedder.model.dimensions), "embedding_dimensions"),
            ):
                cursor = output.execute(
                    "UPDATE index_meta SET value = ? WHERE key = ?",
                    (value, key),
                )
                if cursor.rowcount != 1:
                    raise ValueError(f"索引メタデータがありません: {key}")
            output.commit()
        finally:
            output.close()
            source.close()

        temporary_path.rename(output_path)
        return len(chunks)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
