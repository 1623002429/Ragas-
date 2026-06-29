"""
Excel 数据加载模块

从富士康QA对.xlsx 读取问答数据，用于 RAGAS 评估。

Excel 结构（4列）:
- 原始问题（中文）: 原始问题
- 标准回答: 预期的标准答案
- 关键词: 关键词（分号分隔）
- 问法变体样例: 问法变体（竖线分隔）

评估逻辑:
- 知识库文档：标准回答（作为 RAG 检索源）
- 查询：原始问题 + 问法变体
- 参考答案：标准回答
- RAG 系统检索到最相关的标准回答后，用 DeepSeek-V3.2 生成回答
- RAGAS 评估生成的回答与参考答案的匹配度
"""

import pandas as pd


def load_qa_from_excel(excel_path: str) -> dict:
    """
    从 Excel 文件加载 QA 数据。

    Args:
        excel_path: Excel 文件路径。

    Returns:
        包含以下字段的字典:
        - documents: 标准回答列表（作为 RAG 知识库）
        - queries: 查询列表（原始问题）
        - references: 参考答案列表（标准回答）
        - query_variants: 问法变体列表
        - keywords: 关键词列表
        - raw_data: 原始 DataFrame
    """
    df = pd.read_excel(excel_path)

    # 标准回答作为知识库文档
    documents = df["标准回答"].dropna().tolist()

    # 原始问题作为查询
    queries = df["原始问题（中文）"].dropna().tolist()

    # 标准回答作为参考答案
    references = df["标准回答"].dropna().tolist()

    # 问法变体（竖线分隔）
    query_variants = []
    for variants_str in df["问法变体样例"].fillna(""):
        if variants_str:
            query_variants.append(
                [v.strip() for v in str(variants_str).split("|") if v.strip()]
            )
        else:
            query_variants.append([])

    # 关键词（分号分隔）
    keywords = []
    for kw_str in df["关键词"].fillna(""):
        if kw_str:
            keywords.append(
                [k.strip() for k in str(kw_str).split(";") if k.strip()]
            )
        else:
            keywords.append([])

    return {
        "documents": documents,
        "queries": queries,
        "references": references,
        "query_variants": query_variants,
        "keywords": keywords,
        "raw_data": df,
    }


def load_qa_with_variants(excel_path: str) -> dict:
    """
    从 Excel 加载 QA 数据，并将问法变体也作为独立查询展开。

    每个问法变体都会生成一条评估数据，参考答案为对应的标准回答。

    Returns:
        包含以下字段的字典:
        - documents: 标准回答列表（去重，作为 RAG 知识库）
        - queries: 所有查询列表（原始问题 + 问法变体）
        - references: 对应的参考答案列表
        - query_types: 查询类型（"原始问题" 或 "问法变体"）
    """
    df = pd.read_excel(excel_path)

    documents = df["标准回答"].dropna().tolist()

    queries = []
    references = []
    query_types = []

    for _, row in df.iterrows():
        question = row.get("原始问题（中文）", "")
        answer = row.get("标准回答", "")
        variants_str = row.get("问法变体样例", "")

        if pd.isna(question) or pd.isna(answer):
            continue

        # 原始问题
        queries.append(str(question).strip())
        references.append(str(answer).strip())
        query_types.append("原始问题")

        # 问法变体
        if pd.notna(variants_str) and str(variants_str).strip():
            for v in str(variants_str).split("|"):
                v = v.strip()
                if v:
                    queries.append(v)
                    references.append(str(answer).strip())
                    query_types.append("问法变体")

    return {
        "documents": documents,
        "queries": queries,
        "references": references,
        "query_types": query_types,
    }
