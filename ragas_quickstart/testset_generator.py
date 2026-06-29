"""
测试集自动生成模块

支持两种模式：
1. 全局生成：根据知识库文档自动生成测试集（RAGAS TestsetGenerator）
2. 逐条生成：对每条原始问题，LLM 基于相关知识库文档生成 N 条同类变体问题

生成的问题类型（默认分布）：
- 单跳具体查询 (50%): 针对单个文档的直接问题
- 多跳抽象查询 (25%): 需要综合多个文档信息的抽象问题
- 多跳具体查询 (25%): 需要跨文档查找具体信息的问题
"""

import json

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator

from ragas_quickstart.config import Config
from ragas_quickstart.log_config import logger
from ragas_quickstart.rag import QianfanEmbeddings


def _get_llm_client():
    """获取 LLM 客户端。"""
    api_key = Config.QIANFAN_API_KEY
    return ChatOpenAI(
        model=Config.LLM_MODEL,
        api_key=api_key,
        base_url=Config.QIANFAN_BASE_URL,
        timeout=Config.API_TIMEOUT,
        max_retries=Config.MAX_RETRIES,
    )


def generate_testset(
    documents: list[str],
    testset_size: int = 10,
) -> dict:
    """
    根据知识库文档自动生成测试集（全局生成模式）。

    LLM 会阅读文档内容，自动出题并生成参考答案。
    不依赖原始问题，完全从文档内容出发。
    """
    api_key = Config.QIANFAN_API_KEY
    if not api_key:
        raise ValueError("请设置环境变量 QIANFAN_API_KEY")

    base_url = Config.QIANFAN_BASE_URL

    generator_llm = LangchainLLMWrapper(_get_llm_client())

    qianfan_emb = QianfanEmbeddings(
        api_key=api_key,
        base_url=base_url,
        model=Config.EMBEDDING_MODEL,
    )
    generator_embeddings = LangchainEmbeddingsWrapper(qianfan_emb)

    MIN_CHARS = 500
    merged_docs = []
    current_text = ""

    for text in documents:
        text = text.strip()
        if not text:
            continue
        if len(current_text) + len(text) < MIN_CHARS:
            current_text += "\n\n" + text if current_text else text
        else:
            if current_text:
                merged_docs.append(current_text)
            current_text = text
    if current_text:
        merged_docs.append(current_text)

    if len(merged_docs) == 1 and len(merged_docs[0]) < MIN_CHARS:
        all_text = "\n\n".join(d.strip() for d in documents if d.strip())
        merged_docs = [all_text] if all_text else []

    if not merged_docs:
        raise ValueError("文档内容为空，无法生成测试问题")

    docs = [Document(page_content=text) for text in merged_docs]

    logger.info(f"原始文档: {len(documents)} 篇 → 合并后: {len(docs)} 篇 (每篇 >= {MIN_CHARS} 字符)")
    logger.info(f"目标生成问题数: {testset_size}")
    logger.info(f"生成 LLM: {Config.LLM_MODEL} (千帆 API)")
    logger.info("正在生成... (可能需要几分钟)")

    generator = TestsetGenerator(
        llm=generator_llm,
        embedding_model=generator_embeddings,
    )

    testset = generator.generate_with_langchain_docs(
        docs,
        testset_size=testset_size,
    )

    df = testset.to_pandas()

    queries = []
    references = []
    for _, row in df.iterrows():
        query = str(row.get("user_input", row.get("question", "")))
        reference = str(
            row.get("reference", row.get("reference_answer", row.get("ground_truth", "")))
        )
        if query and query != "nan":
            queries.append(query)
            references.append(reference if reference and reference != "nan" else "")

    logger.info(f"生成完成! 共 {len(queries)} 条测试问题")

    logger.info("生成的问题预览 (前5条):")
    for i, q in enumerate(queries[:5]):
        logger.info(f"  [{i+1}] {q[:80]}...")

    return {
        "queries": queries,
        "references": references,
        "documents": documents,
        "testset": testset,
    }


def generate_per_query(
    queries: list[str],
    references: list[str],
    sources: list[str],
    documents: list[str],
    variants_per_query: int = 2,
) -> tuple:
    """
    对每条原始问题，LLM 基于知识库文档生成 N 条同类变体问题。

    流程：
    1. 对每条原始问题，从知识库中检索相关文档
    2. LLM 根据"原始问题 + 参考答案 + 相关文档内容"生成 N 条不同问法的问题
    3. 所有生成的问题共享原始问题的参考答案

    Args:
        queries: 原始问题列表
        references: 原始参考答案列表
        sources: 来源文件列表
        documents: 知识库文档内容列表
        variants_per_query: 每条原始问题生成几条变体（默认2条）

    Returns:
        (扩展后的queries, 扩展后的references, 扩展后的sources)
    """
    if not documents:
        logger.warning("没有知识库文档，无法生成变体问题")
        return queries, references, sources

    llm = _get_llm_client()

    # 合并文档作为上下文
    all_docs = "\n\n---\n\n".join(d[:3000] for d in documents[:10] if d.strip())
    if len(all_docs) > 15000:
        all_docs = all_docs[:15000] + "\n...(文档内容已截断)"

    logger.info(f"[逐条生成] 对 {len(queries)} 条原始问题，每条生成 {variants_per_query} 条变体")
    logger.info(f"[逐条生成] 总计将生成 {len(queries) * variants_per_query} 条新问题")

    prompt_template = """你是一个测试用例生成专家。请根据以下信息，生成 {variants_per_query} 个与原问题同类但问法不同的测试问题。

【知识库文档内容】
{all_docs}

【原始问题】
{query}

【参考答案】
{reference}

【要求】
1. 生成 {variants_per_query} 个问题，每个问题应：
   - 与原问题考察同一个知识点/同一类信息
   - 用不同的措辞、角度、场景来提问
   - 答案应能从知识库文档中找到
2. 输出格式为 JSON 数组，每个元素是 {{"question": "...", "reference": "..."}}

请只输出 JSON，不要加任何解释："""

    new_queries = list(queries)
    new_references = list(references)
    new_sources = list(sources)
    total_generated = 0

    for idx, (query, ref, src) in enumerate(zip(queries, references, sources)):
        try:
            prompt = prompt_template.format(
                variants_per_query=variants_per_query,
                all_docs=all_docs,
                query=query,
                reference=ref if ref else "（无参考答案）",
            )

            response = llm.invoke(prompt)
            content = response.content if hasattr(response, 'content') else str(response)

            # 清理 JSON 标记
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]

            generated = json.loads(content.strip())

            if isinstance(generated, list):
                for item in generated:
                    if isinstance(item, dict):
                        q = item.get("question", "")
                        r = item.get("reference", ref)
                        if q and q != query:  # 排除和原问题完全一样的
                            new_queries.append(q)
                            new_references.append(r if r else ref)
                            new_sources.append(f"{src}(生成)")
                            total_generated += 1

            logger.info(f"  [{idx+1}/{len(queries)}] 生成 {len(generated) if isinstance(generated, list) else 0} 条变体 <- {query[:40]}...")

        except Exception as e:
            logger.warning(f"  [{idx+1}/{len(queries)}] 生成失败: {e} <- {query[:40]}...")
            continue

    logger.info(f"[逐条生成] 完成! 新增 {total_generated} 条，共 {len(new_queries)} 条查询")
    return new_queries, new_references, new_sources
