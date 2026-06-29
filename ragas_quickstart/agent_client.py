"""
外部 Agent 客户端模块

当配置了 AGENT_API_URL 时，用外部 Agent 回答问题，而不是本地 RAG。
适用于对接已有的知识库 / 智能客服 / 企业内部 Agent 系统。

调用方式：POST 请求，发送 {"query": "问题"}，返回 {"answer": "回答", "contexts": ["引用文档1", ...]}

示例 .env 配置：
    AGENT_API_URL=http://localhost:8000/chat
    AGENT_API_KEY=Bearer xxx（可选）
    AGENT_API_TIMEOUT=120
"""

import requests

from ragas_quickstart.config import Config
from ragas_quickstart.log_config import logger


class AgentClient:
    """外部 Agent API 客户端。"""

    def __init__(self):
        self.api_url = Config.AGENT_API_URL
        self.api_key = Config.AGENT_API_KEY
        self.timeout = Config.AGENT_API_TIMEOUT
        logger.info(f"外部 Agent 模式: {self.api_url}")

    def query(self, question: str) -> dict:
        """
        调用外部 Agent API。

        Args:
            question: 用户问题

        Returns:
            {"answer": "回答", "contexts": ["引用文档1", ...]}
        """
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = self.api_key

        payload = {"query": question}

        resp = requests.post(
            self.api_url,
            json=payload,
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()

        # 兼容多种返回格式
        answer = (
            data.get("answer")
            or data.get("response")
            or data.get("result")
            or data.get("content")
            or ""
        )
        contexts = (
            data.get("contexts")
            or data.get("context")
            or data.get("documents")
            or data.get("sources")
            or []
        )
        # contexts 可能是字符串，统一转成列表
        if isinstance(contexts, str):
            contexts = [contexts]

        return {"answer": answer, "contexts": contexts}
