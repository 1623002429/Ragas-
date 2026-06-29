"""
RAG 系统模块

实现一个简单的 RAG（检索增强生成）系统，包含三个核心能力：
  1. 文档向量化 — 用千帆 embedding-v1 把文档转成向量
  2. 文档检索   — 用余弦相似度找到最相关的 top-k 篇文档
  3. 回答生成   — 用 DeepSeek-V3.2 基于检索到的文档生成回答

使用百度千帆 API（兼容 OpenAI 接口格式）。

特性：
  - API 调用超时控制（Config.API_TIMEOUT）
  - 自动重试，指数退避（Config.MAX_RETRIES）
  - 日志记录
  - 支持同步和异步调用（RAGAS TestsetGenerator 需要异步）
"""

import asyncio
import functools
import time

import numpy as np
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI, OpenAI

from ragas_quickstart.config import Config
from ragas_quickstart.log_config import logger

# 以下常量从 Config 读取，供其他模块导入使用。
# 注意：这些是模块加载时的快照，如果运行中调用了 Config.reload()，
# 请直接使用 Config.XXX 而非这些常量。
QIANFAN_BASE_URL = Config.QIANFAN_BASE_URL
DEFAULT_LLM_MODEL = Config.LLM_MODEL
DEFAULT_EMBEDDING_MODEL = Config.EMBEDDING_MODEL

# 千帆 embedding-v1 单次输入限制 1000 字符，超出需截断
EMBEDDING_MAX_CHARS = 1000


def retry_on_exception(max_retries=None, delay=None, exceptions=(Exception,)):
    """
    装饰器：API 调用失败时自动重试（指数退避）。

    每次重试的等待时间 = delay * 2^attempt（第1次等1秒，第2次等2秒，第3次等4秒...）
    同时支持同步函数和异步函数。

    Args:
        max_retries: 最大重试次数，默认从 Config.MAX_RETRIES 读取。
        delay: 初始重试延迟（秒），默认从 Config.RETRY_DELAY 读取。
        exceptions: 需要重试的异常类型，默认捕获所有异常。
    """
    if max_retries is None:
        max_retries = Config.MAX_RETRIES
    if delay is None:
        delay = Config.RETRY_DELAY

    def decorator(func):
        # --- 异步函数版本 ---
        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                last_exception = None
                for attempt in range(max_retries + 1):
                    try:
                        return await func(*args, **kwargs)
                    except exceptions as e:
                        last_exception = e
                        if attempt < max_retries:
                            wait = delay * (2 ** attempt)
                            logger.warning(
                                f"{func.__name__} 第 {attempt+1}/{max_retries} 次重试 "
                                f"(等待 {wait:.1f}s): {e}"
                            )
                            await asyncio.sleep(wait)
                        else:
                            logger.error(f"{func.__name__} 重试 {max_retries} 次后仍失败: {e}")
                raise last_exception
            return async_wrapper

        # --- 同步函数版本 ---
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        wait = delay * (2 ** attempt)
                        logger.warning(
                            f"{func.__name__} 第 {attempt+1}/{max_retries} 次重试 "
                            f"(等待 {wait:.1f}s): {e}"
                        )
                        time.sleep(wait)
                    else:
                        logger.error(f"{func.__name__} 重试 {max_retries} 次后仍失败: {e}")
            raise last_exception
        return wrapper

    return decorator


class QianfanEmbeddings:
    """
    千帆 Embedding 封装。

    为什么需要这个类？
    - 千帆 API 兼容 OpenAI 格式，但 langchain-openai 的 OpenAIEmbeddings
      内部有批量分片逻辑，和千帆不完全兼容。
    - 所以我们自己封装，逐条调用，同时提供 LangChain 需要的接口方法。

    提供两套接口：
    - 自定义接口: embed_text() / embed_texts()
    - LangChain 接口: embed_query() / embed_documents() / aembed_query() / aembed_documents()
    """

    def __init__(self, api_key: str, base_url: str, model: str = DEFAULT_EMBEDDING_MODEL):
        timeout = Config.API_TIMEOUT
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.async_client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model

    @retry_on_exception()
    def embed_text(self, text: str) -> list[float]:
        """获取单个文本的嵌入向量（同步）。"""
        # 千帆限制单次 input 最多 1000 字符，超出截断
        truncated = text[:EMBEDDING_MAX_CHARS] if len(text) > EMBEDDING_MAX_CHARS else text
        resp = self.client.embeddings.create(model=self.model, input=truncated)
        return resp.data[0].embedding

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """获取多个文本的嵌入向量（逐条调用，确保兼容千帆）。"""
        return [self.embed_text(t) for t in texts]

    # --- 以下方法为兼容 LangChain Embeddings 接口 ---

    def embed_query(self, text: str) -> list[float]:
        """LangChain 接口：获取查询的向量。"""
        return self.embed_text(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """LangChain 接口：获取文档的向量。"""
        return self.embed_texts(texts)

    @retry_on_exception()
    async def aembed_query(self, text: str) -> list[float]:
        """LangChain 接口：异步获取查询的向量（RAGAS TestsetGenerator 需要）。"""
        truncated = text[:EMBEDDING_MAX_CHARS] if len(text) > EMBEDDING_MAX_CHARS else text
        resp = await self.async_client.embeddings.create(model=self.model, input=truncated)
        return resp.data[0].embedding

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """LangChain 接口：异步获取多个文档的向量。"""
        results = await asyncio.gather(*[self.aembed_query(t) for t in texts])
        return list(results)


class RAG:
    """
    RAG 系统：检索增强生成。

    工作流程：
      用户提问 → embed_text(问题) → 余弦相似度找 top-k 文档 → LLM 基于文档生成回答

    使用示例:
      rag = RAG()
      rag.load_documents(["文档1内容", "文档2内容"])
      docs = rag.get_most_relevant_docs("用户问题")  # 返回最相关的3篇文档
      answer = rag.generate_answer("用户问题", docs)
    """

    def __init__(
        self,
        model: str = DEFAULT_LLM_MODEL,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ):
        """
        初始化 RAG 系统。

        Args:
            model: LLM 模型名称（负责生成回答），默认 deepseek-v3.2
            embedding_model: 向量模型名称（负责文档检索），默认 embedding-v1
        """
        api_key = Config.QIANFAN_API_KEY
        if not api_key:
            raise ValueError(
                "请设置环境变量 QIANFAN_API_KEY，格式为: bce-v3/ALTAK-xxx/yyy"
            )

        base_url = Config.QIANFAN_BASE_URL

        # LLM（用于生成回答）
        self.llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout=Config.API_TIMEOUT,
            max_retries=Config.MAX_RETRIES,
        )

        # 向量模型（用于文档检索）
        self.embeddings = QianfanEmbeddings(
            api_key=api_key,
            base_url=base_url,
            model=embedding_model,
        )

        self.doc_embeddings = None  # 文档向量缓存
        self.docs = None            # 原始文档列表
        logger.info(f"RAG 系统初始化完成 (LLM={model}, Embedding={embedding_model})")

    def load_documents(self, documents: list[str]) -> None:
        """
        加载文档并计算其嵌入向量。

        Args:
            documents: 文档字符串列表。
        """
        if not documents:
            raise ValueError("文档列表为空，无法加载。")

        self.docs = documents
        logger.info(f"开始计算 {len(documents)} 篇文档的嵌入向量...")
        self.doc_embeddings = self.embeddings.embed_texts(documents)
        logger.info(f"文档向量化完成，维度: {len(self.doc_embeddings[0])}")

    def get_most_relevant_docs(self, query: str, top_k: int = 3) -> list[str]:
        """
        为给定查询找到最相关的文档（基于余弦相似度）。

        Args:
            query: 用户查询字符串。
            top_k: 返回最相关的前 K 篇文档，默认 3 篇。

        Returns:
            最相关的 top_k 篇文档列表，按相似度从高到低排序。
        """
        if not self.docs or not self.doc_embeddings:
            raise ValueError("文档尚未加载，请先调用 load_documents()。")

        # 1. 把查询转成向量
        query_embedding = self.embeddings.embed_text(query)

        # 2. 计算查询与每篇文档的余弦相似度
        similarities = [
            np.dot(query_embedding, doc_emb)
            / (np.linalg.norm(query_embedding) * np.linalg.norm(doc_emb))
            for doc_emb in self.doc_embeddings
        ]

        # 3. 取相似度最高的 top_k 篇
        k = min(top_k, len(self.docs))
        top_indices = np.argsort(similarities)[-k:][::-1]  # 降序排列
        top_docs = [self.docs[int(i)] for i in top_indices]
        logger.debug(f"检索完成，返回 top-{k} 文档，最高相似度: {similarities[top_indices[0]]:.4f}")
        return top_docs

    @retry_on_exception()
    def generate_answer(self, query: str, relevant_docs: list[str]) -> str:
        """
        基于检索到的文档生成回答。

        Args:
            query: 用户查询字符串。
            relevant_docs: 检索到的相关文档列表。

        Returns:
            LLM 生成的回答字符串。
        """
        # 把文档列表拼成文本，每篇用分隔符隔开
        docs_text = "\n\n---\n\n".join(relevant_docs)
        prompt = f"问题: {query}\n\n参考文档:\n{docs_text}"

        messages = [
            (
                "system",
                "你是一个助手，只能根据给定的参考文档来回答问题。"
                "如果文档中没有相关信息，请说明无法从文档中找到答案。",
            ),
            ("human", prompt),
        ]

        ai_msg = self.llm.invoke(messages)
        return ai_msg.content
