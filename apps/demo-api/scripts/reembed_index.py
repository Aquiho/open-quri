"""既存の index.sqlite を指定した埋め込みモデルで作り直すCLI"""

import argparse
import asyncio
import sys
from pathlib import Path

# scripts/ から直接実行できるよう、apps/demo-api をパスに追加する
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import ValidationError  # noqa: E402

from src.config import AgentSettings  # noqa: E402
from src.infrastructure.index_db import IndexNotFoundError, IndexSchemaMismatchError  # noqa: E402
from src.infrastructure.index_reembedder import reembed_index  # noqa: E402
from src.infrastructure.llm_provider import create_llm_provider  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="既存の教材索引を別の埋め込みモデルで再埋め込みする"
    )
    parser.add_argument("--input", type=Path, required=True, help="元のindex.sqlite")
    parser.add_argument("--output", type=Path, required=True, help="新しく作るindex.sqlite")
    args = parser.parse_args(argv)

    try:
        settings = AgentSettings()
        embedder = create_llm_provider(settings).create_embedder()
    except (RuntimeError, ValidationError) as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 1

    try:
        chunk_count = asyncio.run(reembed_index(args.input, args.output, embedder))
    except (
        FileExistsError,
        FileNotFoundError,
        IndexNotFoundError,
        IndexSchemaMismatchError,
        ValueError,
    ) as error:
        print(f"エラー: {error}", file=sys.stderr)
        return 1

    print(
        f"索引を再埋め込みしました: {args.output}\n"
        f"  埋め込み: {embedder.model.name}（{embedder.model.dimensions} 次元）\n"
        f"  chunks:   {chunk_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
