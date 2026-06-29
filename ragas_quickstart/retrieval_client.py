"""
外部召回接口客户端模块

当配置了 RETRIEVAL_API_URL 时，用外部接口检索文档，回答仍用本地 LLM 生成。
适用于：你有一个现成的召回/检索接口，但没有回答生成接口的场景。

流程：问题 → 调外部召回接口拿文档 → 本地 LLM 基于文档生成回答 → 评估

调用方式：POST 请求，发送 {"query": "问题"}，返回 {"contexts": ["文档1", "文档2", ...]}

示例 .env 配置：
    RETRIEVAL_API_URL=http://localhost:8000/retrieve
    RETRIEVAL_API_KEY=Bearer xxx（可选）
"""

import requests

from ragas_quickstart.config import Config
from ragas_quickstart.log_config import logger


class RetrievalClient:
    """外部召回接口客户端。"""

    def __init__(self):
        self.api_url = Config.RETRIEVAL_API_URL
        self.api_key = Config.RETRIEVAL_API_KEY
        self.timeout = Config.AGENT_API_TIMEOUT
        logger.info(f"外部召回接口模式: {self.api_url}")

    def retrieve(self, query: str, top_k: int = 3) -> list:
        """
        调用外部召回接口，获取相关文档。

        Args:
            query: 用户问题
            top_k: 返回文档数量（传给接口，接口不一定遵守）

        Returns:
            文档内容列表 ["文档1", "文档2", ...]
        """
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = self.api_key

        payload = {"query": query, "top_k": top_k}

        resp = requests.post(
            self.api_url,
            json=payload,
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()

        # 兼容多种返回格式
        contexts = (
            data.get("contexts")
            or data.get("context")
            or data.get("documents")
            or data.get("docs")
            or data.get("results")
            or data.get("sources")
            or []
        )

        # contexts 可能是字符串、字典列表，统一转成字符串列表
        if isinstance(contexts, str):
            contexts = [contexts]
        elif isinstance(contexts, list):
            normalized = []
            for item in contexts:
                if isinstance(item, str):
                    normalized.append(item)
                elif isinstance(item, dict):
                    # 取常见字段
                    text = (
                        item.get("content")
                        or item.get("text")
                        or item.get("page_content")
                        or item.get("document")
                        or item.get("passage")
                        or ""
                    )
                    if text:
                        normalized.append(text)
            contexts = normalized

        # 限制返回数量
        return contexts[:top_k] if contexts else []
