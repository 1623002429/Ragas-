"""
多格式文件加载器

支持从多种文件格式加载 QA 数据，用于 RAGAS 评估。

支持的格式：
- .xlsx / .xls  : Excel 文件，需包含「问题」和「回答」列
- .csv          : CSV 文件，需包含「问题」和「回答」列
- .txt          : 纯文本文件，作为知识库文档
- .docx         : Word 文档，提取文本作为知识库文档

支持两种使用模式：
1. QA 模式（有问答对）：Excel/CSV 包含问题和答案，用于完整 RAGAS 评估
2. 文档模式（纯文档）：txt/docx 作为知识库，需配合查询列表使用

Excel/CSV 列名自动识别（不区分大小写、支持中英文）：
- 问题列: question, 问题, 原始问题, 原始问题（中文）, query
- 回答列: answer, 回答, 标准回答, 标准答案, response, reference
- 关键词列（可选）: keywords, 关键词
- 变体列（可选）: variants, 问法变体, 问法变体样例
"""

import os
import glob

import pandas as pd


# 列名别名映射（小写匹配）
COLUMN_ALIASES = {
    "question": ["question", "问题", "原始问题", "原始问题（中文）", "原始问题(中文)", "query", "user_input", "q"],
    "answer": ["answer", "回答", "标准回答", "标准答案", "response", "reference", "a"],
    "keywords": ["keywords", "关键词", "keyword"],
    "variants": ["variants", "问法变体", "问法变体样例", "问法变体樣例"],
}


def _find_column(df_columns: list, alias_key: str) -> str | None:
    """在 DataFrame 列名中查找匹配的别名。"""
    aliases = COLUMN_ALIASES.get(alias_key, [])
    col_lower_map = {str(c).lower().strip(): c for c in df_columns}
    for alias in aliases:
        if alias.lower() in col_lower_map:
            return col_lower_map[alias.lower()]
    return None


def load_excel_qa(filepath: str) -> dict | None:
    """
    从 Excel/CSV 文件加载 QA 数据。

    Returns:
        包含 documents, queries, references, query_variants, keywords 的字典。
        如果文件没有问答列，返回 None。
    """
    if filepath.lower().endswith(".csv"):
        encodings = ["utf-8-sig", "utf-8", "gbk", "gb2312", "latin-1"]
        df = None
        for enc in encodings:
            try:
                df = pd.read_csv(filepath, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
            except Exception as e:
                from ragas_quickstart.log_config import logger
                logger.warning(f"读取 CSV 失败 (编码={enc}) {filepath}: {e}")
                continue
        if df is None:
            return None
    else:
        df = pd.read_excel(filepath)

    q_col = _find_column(list(df.columns), "question")
    a_col = _find_column(list(df.columns), "answer")

    if q_col is None or a_col is None:
        return None

    kw_col = _find_column(list(df.columns), "keywords")
    var_col = _find_column(list(df.columns), "variants")

    # 先过滤掉问题列或回答列为空的行，确保长度一致
    valid_mask = df[q_col].notna() & df[a_col].notna()
    df_valid = df[valid_mask].copy()

    documents = df_valid[a_col].astype(str).tolist()
    queries = df_valid[q_col].astype(str).tolist()
    references = df_valid[a_col].astype(str).tolist()

    query_variants = []
    if var_col:
        for v in df_valid[var_col].fillna(""):
            if v and str(v).strip():
                query_variants.append([x.strip() for x in str(v).split("|") if x.strip()])
            else:
                query_variants.append([])
    else:
        query_variants = [[]] * len(queries)

    keywords = []
    if kw_col:
        for k in df_valid[kw_col].fillna(""):
            if k and str(k).strip():
                keywords.append([x.strip() for x in str(k).split(";") if x.strip()])
            else:
                keywords.append([])
    else:
        keywords = [[]] * len(queries)

    return {
        "documents": documents,
        "queries": queries,
        "references": references,
        "query_variants": query_variants,
        "keywords": keywords,
        "source": filepath,
        "format": "qa",
    }


def load_text_document(filepath: str) -> str | None:
    """
    从 txt 文件加载纯文本作为知识库文档。

    Returns:
        文件文本内容。如果读取失败返回 None。
    """
    try:
        for encoding in ["utf-8", "gbk", "utf-16", "latin-1"]:
            try:
                with open(filepath, "r", encoding=encoding) as f:
                    return f.read().strip()
            except (UnicodeDecodeError, UnicodeError):
                continue
    except Exception:
        return None
    return None


def load_docx_document(filepath: str) -> str | None:
    """
    从 .docx 文件加载文本作为知识库文档。

    Returns:
        文档文本内容。如果读取失败返回 None。
    """
    try:
        from docx import Document

        doc = Document(filepath)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs) if paragraphs else None
    except ImportError:
        print("  提示: 读取 Word 文件需要安装 python-docx (pip install python-docx)")
        return None
    except Exception:
        return None


def load_single_file(filepath: str) -> dict | None:
    """
    加载单个文件，自动识别格式。

    Returns:
        对于 QA 文件（Excel/CSV）: 返回包含 documents, queries, references 等的字典
        对于纯文档（txt/docx）: 返回 {"documents": [text], "format": "doc", "source": filepath}
        无法识别或读取失败: 返回 None
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext in (".xlsx", ".xls", ".csv"):
        return load_excel_qa(filepath)
    elif ext == ".txt":
        text = load_text_document(filepath)
        if text:
            return {"documents": [text], "format": "doc", "source": filepath}
        return None
    elif ext == ".docx":
        text = load_docx_document(filepath)
        if text:
            return {"documents": [text], "format": "doc", "source": filepath}
        return None
    else:
        return None


def load_directory(
    directory: str,
    recursive: bool = True,
) -> dict:
    """
    扫描整个文件夹，自动加载所有支持的文件。

    QA 文件（Excel/CSV）的问答对会被提取为 queries 和 references。
    纯文档文件（txt/docx）会作为知识库文档加入 documents。
    所有 QA 文件中的标准回答也会加入 documents 作为知识库。

    Args:
        directory: 要扫描的文件夹路径。
        recursive: 是否递归扫描子文件夹。

    Returns:
        {
            "documents": list[str],     # 所有知识库文档
            "queries": list[str],        # 所有查询
            "references": list[str],     # 所有参考答案
            "qa_files": list[str],       # 识别到的 QA 文件
            "doc_files": list[str],      # 识别到的文档文件
            "skipped": list[str],        # 跳过的文件
        }
    """
    extensions = {".xlsx", ".xls", ".csv", ".txt", ".docx"}

    # 排除项目自身文件（非数据文件）
    exclude_filenames = {
        "requirements.txt", "readme.md", ".env", ".env.example",
        ".gitignore", "run.py",
    }
    exclude_dirs = {"__pycache__", ".git", "node_modules", "venv", "env"}
    # txt 文件最小有效长度（排除空文件或配置文件）
    min_text_length = 20

    if recursive:
        pattern = os.path.join(directory, "**", "*")
        all_files = glob.glob(pattern, recursive=True)
    else:
        all_files = glob.glob(os.path.join(directory, "*"))

    all_documents = []
    all_queries = []
    all_references = []
    all_sources = []  # 每条查询的来源文件名
    qa_files = []
    doc_files = []
    skipped = []

    for filepath in sorted(all_files):
        if not os.path.isfile(filepath):
            continue

        filename = os.path.basename(filepath).lower()

        # 跳过项目自身文件
        if filename in exclude_filenames:
            continue
        # 跳过排除目录中的文件
        parts = filepath.replace("\\", "/").split("/")
        if any(part.lower() in exclude_dirs for part in parts):
            continue
        # 跳过 .py 文件
        if filename.endswith(".py"):
            continue

        ext = os.path.splitext(filepath)[1].lower()
        if ext not in extensions:
            continue

        result = load_single_file(filepath)
        if result is None:
            skipped.append(filepath)
            continue

        file_display_name = os.path.basename(filepath)

        if result["format"] == "qa":
            qa_files.append(filepath)
            all_documents.extend(result["documents"])
            all_queries.extend(result["queries"])
            all_references.extend(result["references"])
            all_sources.extend([file_display_name] * len(result["queries"]))
        elif result["format"] == "doc":
            # 跳过过短的文本（可能是配置文件）
            doc_text = result["documents"][0] if result["documents"] else ""
            if len(doc_text) < min_text_length:
                skipped.append(filepath)
                continue
            doc_files.append(filepath)
            all_documents.extend(result["documents"])

    return {
        "documents": all_documents,
        "queries": all_queries,
        "references": all_references,
        "sources": all_sources,
        "qa_files": qa_files,
        "doc_files": doc_files,
        "skipped": skipped,
    }
