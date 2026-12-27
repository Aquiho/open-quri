"""AgentSettings - アプリケーション設定"""

from typing import Literal

from pydantic_settings import BaseSettings

# チャット応答と質問の埋め込みに使う API の提供元。索引を作るときにも同じ値を使う
LlmProviderName = Literal["openai", "gemini", "bedrock"]


class AgentSettings(BaseSettings):
    """アプリケーション設定"""

    llm_provider: LlmProviderName = "openai"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    aws_region: str = ""
    answer_agent_model_name: str = ""
    index_db_path: str = "data/index.sqlite"
    chat_db_path: str = "data/chat.sqlite"
    materials_dir: str = "data/materials"
    public_base_url: str = "http://localhost:8001"
    cors_origins: str = "http://localhost:5173"
    # 1 にすると、質問ごとに回答までの流れをターミナルと quri_trace_file（JSONL）に書き出す
    quri_trace: bool = False
    quri_trace_file: str = "data/traces.jsonl"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    def require_api_key(self) -> str:
        """OpenAI または Gemini の API キーを返す。

        Raises:
            RuntimeError: そのキーが未設定の場合（設定方法を案内する）
        """
        match self.llm_provider:
            case "openai":
                api_key, env_name, placeholder = self.openai_api_key, "OPENAI_API_KEY", "openai"
            case "gemini":
                api_key, env_name, placeholder = self.gemini_api_key, "GEMINI_API_KEY", "gemini"
            case "bedrock":
                raise RuntimeError(
                    "Bedrock は API キーではなく AWS SDK の認証情報を使います。"
                    "AWS_PROFILE などで認証情報を設定してください。"
                )
        if not api_key:
            raise RuntimeError(
                f"{env_name} が設定されていません（LLM_PROVIDER={self.llm_provider}）。\n"
                ".env ファイルに以下を設定してください:\n"
                f"  {env_name}=<your-{placeholder}-api-key>"
            )
        return api_key

    def require_aws_region(self) -> str:
        """Bedrock 接続に使う AWS リージョンを返す。"""
        if not self.aws_region:
            raise RuntimeError(
                "AWS_REGION が設定されていません。\n"
                ".env ファイルに AWS_REGION=<bedrock-region> を設定してください。"
            )
        return self.aws_region
