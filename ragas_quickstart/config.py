"""
配置模块

集中管理所有可配置参数，从环境变量（.env 文件）读取。
修改 .env 文件后，运行时会自动生效，无需改代码。

所有配置项都可以在 .env 文件中覆盖，详见 .env.example。
"""

import os
from dotenv import load_dotenv

# 首次加载 .env 文件
load_dotenv()


class Config:
    """全局配置类，所有参数从环境变量读取。"""

    # === 千帆 API 配置 ===
    QIANFAN_API_KEY: str = ""
    QIANFAN_BASE_URL: str = "https://qianfan.baidubce.com/v2"

    # === 模型配置 ===
    LLM_MODEL: str = "deepseek-v3.2"        # LLM 模型（负责生成回答）
    EMBEDDING_MODEL: str = "embedding-v1"   # 向量模型（负责文档检索）

    # === 并发与超时 ===
    MAX_WORKERS: int = 5     # 并发线程数
    API_TIMEOUT: int = 60    # API 超时（秒）
    MAX_RETRIES: int = 3     # API 失败重试次数
    RETRY_DELAY: float = 1.0 # 重试初始延迟（秒，指数退避）

    # === 日志 ===
    LOG_LEVEL: str = "INFO"  # 日志级别: DEBUG/INFO/WARNING/ERROR

    # === 目录 ===
    OUTPUT_DIR: str = "output"  # 结果输出目录
    DATA_DIR: str = "data"      # 数据文件目录

    # === 外部 Agent 配置（对接已有知识库/Agent 时用） ===
    # 方式1: 完整 Agent（回答+引用文档都由外部返回）→ 填 AGENT_API_URL
    # 方式2: 仅召回接口（只返回文档，回答用本地LLM生成）→ 塱 RETRIEVAL_API_URL
    AGENT_API_URL: str = ""           # 完整 Agent API 地址
    AGENT_API_KEY: str = ""           # Agent API 鉴权 Key（可选）
    AGENT_API_TIMEOUT: int = 120      # Agent API 超时（秒）

    # === 外部召回接口配置（只检索文档，回答用本地 LLM 生成） ===
    RETRIEVAL_API_URL: str = ""       # 召回接口地址，如 http://localhost:8000/retrieve
    RETRIEVAL_API_KEY: str = ""       # 召回接口鉴权 Key（可选）

    @classmethod
    def _load_from_env(cls):
        """从环境变量加载所有配置项（消除重复代码）。"""
        cls.QIANFAN_API_KEY = os.environ.get("QIANFAN_API_KEY", "")
        cls.QIANFAN_BASE_URL = os.environ.get("QIANFAN_BASE_URL", "https://qianfan.baidubce.com/v2")
        cls.LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-v3.2")
        cls.EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "embedding-v1")
        cls.MAX_WORKERS = int(os.environ.get("QIANFAN_MAX_WORKERS", "5"))
        cls.API_TIMEOUT = int(os.environ.get("API_TIMEOUT", "60"))
        cls.MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "3"))
        cls.RETRY_DELAY = float(os.environ.get("RETRY_DELAY", "1.0"))
        cls.LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
        cls.OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "output")
        cls.DATA_DIR = os.environ.get("DATA_DIR", "data")
        cls.AGENT_API_URL = os.environ.get("AGENT_API_URL", "")
        cls.AGENT_API_KEY = os.environ.get("AGENT_API_KEY", "")
        cls.AGENT_API_TIMEOUT = int(os.environ.get("AGENT_API_TIMEOUT", "120"))
        cls.RETRIEVAL_API_URL = os.environ.get("RETRIEVAL_API_URL", "")
        cls.RETRIEVAL_API_KEY = os.environ.get("RETRIEVAL_API_KEY", "")

    @classmethod
    def reload(cls) -> None:
        """重新加载配置（.env 文件可能已更新）。"""
        load_dotenv(override=True)
        cls._load_from_env()


# 模块加载时自动读取环境变量
Config._load_from_env()
