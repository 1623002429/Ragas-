"""
RAGAS 评估脚本

这是项目的核心模块，负责调度整个评估流程：
  1. 加载数据文件（自动识别 txt/word/excel/csv）
  2. 运行 RAG 系统收集回答（多线程并发）
  3. 用 RAGAS 框架评估回答质量（3个指标）
  4. 生成评估报告（JSON + HTML + CSV + Excel）

评估指标：
  - 上下文召回率 (Context Recall): 检索到的文档是否覆盖了参考答案的信息
  - 忠实度 (Faithfulness): 回答是否忠实于检索文档（无幻觉）
  - 事实正确性 (Factual Correctness): 回答与参考答案在事实层面是否一致

用法:
  python run.py                              # 自动扫描 data/ 文件夹
  python run.py --dir ./data --max 5         # 指定文件夹，限5条
  python run.py --generate --gen-size 15     # LLM自动出15道题
  python run.py --fresh                      # 清除旧结果重新跑
  python run.py --help                       # 显示帮助
"""

import argparse
import os
import re
import sys
import time
import types

# 兼容修复：ragas 0.4.x 导入 langchain_community.chat_models.vertexai，
# 但新版 langchain-community 已移除该模块，这里创建一个空的占位模块避免报错
try:
    from langchain_community.chat_models import vertexai  # noqa: F401
except ImportError:
    vertexai_module = types.ModuleType("langchain_community.chat_models.vertexai")
    vertexai_module.ChatVertexAI = type("ChatVertexAI", (), {})
    sys.modules["langchain_community.chat_models.vertexai"] = vertexai_module

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, FactualCorrectness, LLMContextRecall

from ragas_quickstart.config import Config
from ragas_quickstart.log_config import logger
from ragas_quickstart.rag import RAG


# ============================================================
# 帮助文本
# ============================================================

HELP_TEXT = """
RAGAS Quickstart - RAG 评估框架
使用百度千帆 API (DeepSeek-V3.2)

用法:
  python run.py [选项]

数据源选项:
  --dir PATH        指定数据文件夹（默认: data/）
  --file PATH       指定单个数据文件
  --files P1,P2     指定多个数据文件，逗号分隔

评估选项:
  --max N           限制评估前 N 条查询
  --variants        包含问法变体
  --generate        LLM 对每条原始问题自动生成变体问题
  --gen-size N      每条原始问题生成几条变体（默认: 2）

控制选项:
  --fresh           清除旧结果，从头开始
  --help            显示此帮助信息

环境变量（可在 .env 文件中配置）:
  QIANFAN_API_KEY     千帆 API Key（必须）
  LLM_MODEL           LLM 模型名（默认: deepseek-v3.2）
  EMBEDDING_MODEL     向量模型名（默认: embedding-v1）
  QIANFAN_MAX_WORKERS 并发线程数（默认: 5）
  API_TIMEOUT         API 超时秒数（默认: 60）
  MAX_RETRIES         API 重试次数（默认: 3）

示例:
  python run.py                                    # 最简单的用法
  python run.py --dir D:\\my_data --max 20         # 指定文件夹，限20条
  python run.py --generate --gen-size 3            # 每条原始问题生成3条变体
  python run.py --fresh                            # 清除旧结果重新跑
"""


# ============================================================
# 参数解析
# ============================================================

def parse_args():
    """解析命令行参数，返回 argparse.Namespace 对象。"""
    parser = argparse.ArgumentParser(
        description="RAGAS Quickstart - RAG 评估框架",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=HELP_TEXT,
        add_help=False,
    )

    # 数据源
    parser.add_argument("--dir", type=str, default=None,
                        help="数据文件夹路径（默认: data/）")
    parser.add_argument("--file", type=str, default=None,
                        help="单个数据文件路径")
    parser.add_argument("--files", type=str, default=None,
                        help="多个数据文件路径，逗号分隔（如: a.xlsx,b.csv）")

    # 评估选项
    parser.add_argument("--max", type=int, default=None,
                        help="限制评估前 N 条查询")
    parser.add_argument("--variants", action="store_true",
                        help="包含问法变体")
    parser.add_argument("--generate", action="store_true",
                        help="对每条原始问题，LLM 生成 N 条同类变体问题")
    parser.add_argument("--gen-size", type=int, default=2,
                        help="每条原始问题生成几条变体（默认: 2）")

    # 控制选项
    parser.add_argument("--fresh", action="store_true",
                        help="清除旧结果，从头开始")
    parser.add_argument("--help", "-h", action="store_true",
                        help="显示帮助信息")

    return parser.parse_args()


# ============================================================
# 数据加载
# ============================================================

def load_data(args):
    """
    根据命令行参数加载数据。

    Returns:
        (documents, queries, references, sources) 四元组
    """
    from ragas_quickstart.file_loader import load_directory, load_single_file

    documents = []
    queries = []
    references = []
    sources = []

    if args.file:
        # --- 模式1: 指定单个文件 ---
        documents, queries, references, sources = load_single_file_data(
            args.file, args.variants
        )
    elif args.files:
        # --- 模式1b: 指定多个文件（逗号分隔） ---
        documents, queries, references, sources = load_multiple_files_data(
            args.files, args.variants
        )
    else:
        # --- 模式2: 扫描文件夹 ---
        scan_dir = resolve_data_dir(args.dir)
        documents, queries, references, sources = load_directory_data(
            scan_dir, args.variants
        )

    # --- 模式3: 自动生成测试问题（逐条生成变体） ---
    if args.generate:
        from ragas_quickstart.testset_generator import generate_per_query
        queries, references, sources = generate_per_query(
            queries=queries,
            references=references,
            sources=sources,
            documents=documents,
            variants_per_query=args.gen_size,
        )

    return documents, queries, references, sources


def load_single_file_data(file_path, use_variants):
    """加载单个文件数据。"""
    from ragas_quickstart.file_loader import load_single_file

    logger.info(f"数据源: 单个文件 ({file_path})")
    if not os.path.exists(file_path):
        logger.error(f"文件不存在 - {file_path}")
        sys.exit(1)

    result = load_single_file(file_path)
    if result is None:
        logger.error("无法识别该文件格式或文件无有效内容")
        sys.exit(1)

    documents = result.get("documents", [])
    if result.get("format") != "qa":
        logger.error("纯文档无查询数据，无法进行评估")
        sys.exit(1)

    queries = result.get("queries", [])
    references = result.get("references", [])
    file_name = os.path.basename(file_path)
    sources = [file_name] * len(queries)
    logger.info(f"格式: QA 问答对, 查询: {len(queries)} 条, 知识库文档: {len(documents)} 篇")

    # 展开问法变体
    if use_variants and result.get("query_variants"):
        queries, references, sources = expand_variants(
            queries, references, sources, result["query_variants"], file_name
        )

    return documents, queries, references, sources


def load_multiple_files_data(files_arg, use_variants):
    """加载多个文件数据（逗号分隔的路径）。"""
    from ragas_quickstart.file_loader import load_single_file

    file_paths = [f.strip() for f in files_arg.split(",") if f.strip()]
    logger.info(f"数据源: {len(file_paths)} 个指定文件")

    all_documents = []
    all_queries = []
    all_references = []
    all_sources = []

    for fp in file_paths:
        if not os.path.exists(fp):
            logger.warning(f"文件不存在，跳过 - {fp}")
            continue

        result = load_single_file(fp)
        if result is None:
            logger.warning(f"无法识别格式，跳过 - {fp}")
            continue

        file_name = os.path.basename(fp)
        docs = result.get("documents", [])
        queries = result.get("queries", [])
        references = result.get("references", [])

        all_documents.extend(docs)
        all_queries.extend(queries)
        all_references.extend(references)
        all_sources.extend([file_name] * len(queries))

        logger.info(f"  - {file_name}: 查询 {len(queries)} 条, 文档 {len(docs)} 篇")

    logger.info(f"汇总: 知识库文档 {len(all_documents)} 篇, 查询 {len(all_queries)} 条")
    return all_documents, all_queries, all_references, all_sources
    """扫描文件夹加载数据。"""
    from ragas_quickstart.file_loader import load_directory, load_excel_qa

    logger.info(f"数据源: 文件夹 ({scan_dir})")
    if not os.path.isdir(scan_dir):
        logger.error(f"文件夹不存在 - {scan_dir}")
        sys.exit(1)

    result = load_directory(scan_dir)
    documents = result.get("documents", [])
    queries = result.get("queries", [])
    references = result.get("references", [])
    sources = result.get("sources", [""] * len(queries))

    # 打印文件列表
    logger.info(f"QA 文件: {len(result['qa_files'])} 个")
    for f in result["qa_files"]:
        logger.info(f"  - {os.path.basename(f)}")
    logger.info(f"文档文件: {len(result['doc_files'])} 个")
    for f in result["doc_files"]:
        logger.info(f"  - {os.path.basename(f)}")
    if result.get("skipped"):
        logger.info(f"跳过: {len(result['skipped'])} 个")

    logger.info(f"汇总: 知识库文档 {len(documents)} 篇, 查询 {len(queries)} 条")

    # 展开问法变体
    if use_variants:
        for qa_file in result["qa_files"]:
            qa_data = load_excel_qa(qa_file)
            if qa_data and qa_data.get("query_variants"):
                qa_name = os.path.basename(qa_file)
                queries, references, sources = expand_variants(
                    queries, references, sources,
                    qa_data["query_variants"], qa_name,
                    qa_data["queries"], qa_data["references"]
                )
        logger.info(f"含问法变体: 共 {len(queries)} 条查询")

    return documents, queries, references, sources


def expand_variants(queries, references, sources, variants_list, file_name,
                    orig_queries=None, orig_references=None):
    """
    把问法变体展开为独立的查询。

    Args:
        queries: 当前查询列表（会被扩展）
        references: 当前参考答案列表（会被扩展）
        sources: 当前来源列表（会被扩展）
        variants_list: 问法变体列表
        file_name: 来源文件名
        orig_queries: 变体对应的原始问题列表（文件夹模式需要）
        orig_references: 变体对应的原始参考答案列表（文件夹模式需要）
    """
    extra_q = []
    extra_r = []
    extra_s = []

    if orig_queries is not None:
        # 文件夹模式：variants_list 和 orig_queries 对应
        for q, variants, ref in zip(orig_queries, variants_list, orig_references):
            for v in variants:
                extra_q.append(v)
                extra_r.append(ref)
                extra_s.append(file_name)
    else:
        # 单文件模式
        for q, variants, ref in zip(queries, variants_list, references):
            for v in variants:
                extra_q.append(v)
                extra_r.append(ref)
                extra_s.append(file_name)

    return queries + extra_q, references + extra_r, sources + extra_s


def resolve_data_dir(dir_arg):
    """确定数据文件夹路径：优先用 --dir 参数，其次 data/，最后当前目录。"""
    if dir_arg:
        return dir_arg
    default_data_dir = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), Config.DATA_DIR)
    if os.path.isdir(default_data_dir):
        return default_data_dir
    return os.getcwd()


def generate_test_queries(documents, gen_size):
    """使用 LLM 自动生成测试问题。"""
    logger.info("[自动生成] 使用 LLM 阅读文档自动出题...")
    from ragas_quickstart.testset_generator import generate_testset

    gen_result = generate_testset(documents=documents, testset_size=gen_size)
    queries = gen_result["queries"]
    references = gen_result["references"]
    sources = ["自动生成"] * len(queries)
    logger.info(f"使用自动生成的 {len(queries)} 条测试问题进行评估")
    return queries, references, sources


# ============================================================
# RAG 评估执行
# ============================================================

def run_rag_collection(rag, manager, queries, references, sources):
    """
    运行 RAG 系统收集评估数据（多线程并发）。

    Returns:
        处理是否被中断 (bool)
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    max_workers = Config.MAX_WORKERS
    total = len(queries)
    logger.info(f"[2/5] 运行 RAG 系统 ({total} 条, {max_workers} 线程)...")

    def process_query(idx, query, reference, source=""):
        """处理单条查询：检索文档 + 生成回答"""
        try:
            relevant_docs = rag.get_most_relevant_docs(query)
            response = rag.generate_answer(query, relevant_docs)
            result = {
                "user_input": query,
                "retrieved_contexts": relevant_docs,
                "response": response,
                "reference": reference,
                "source": source,
            }
            manager.save_result(query, result, status="success")
            return idx, result, None
        except Exception as e:
            error_msg = str(e)
            logger.error(f"查询失败 [{idx}]: {error_msg[:100]}")
            manager.save_result(
                query,
                {"user_input": query, "reference": reference, "source": source},
                status="failed", error=error_msg,
            )
            return idx, None, error_msg

    completed = 0
    failed = 0
    start_time = time.time()

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_query, i, q, r, s): i
                for i, (q, r, s) in enumerate(zip(queries, references, sources))
            }
            for future in as_completed(futures):
                try:
                    idx, result, error = future.result()
                except Exception as e:
                    idx = futures[future]
                    result = None
                    error = str(e)
                    logger.error(f"线程异常: {e}")

                completed += 1
                _log_progress(completed, total, start_time, result, error,
                              idx, queries)

                if not result:
                    failed += 1
    except KeyboardInterrupt:
        logger.warning("用户中断 (Ctrl+C)! 正在保存已完成的结果...")
        return True

    manager.flush()
    return False


def _log_progress(completed, total, start_time, result, error, idx, queries):
    """打印进度日志。"""
    elapsed = time.time() - start_time
    if completed > 0:
        avg = elapsed / completed
        remaining = avg * (total - completed)
        progress = completed / total * 100
    else:
        remaining = 0
        progress = 0

    if result:
        q = result["user_input"]
        q_display = q[:50] + "..." if len(q) > 50 else q
        logger.info(f"[{completed}/{total}] {progress:.0f}% OK   Q: {q_display} (剩余~{remaining:.0f}s)")
    else:
        q = queries[idx]
        q_display = q[:50] + "..." if len(q) > 50 else q
        logger.info(f"[{completed}/{total}] {progress:.0f}% FAIL Q: {q_display}")


def run_agent_collection(agent_client, manager, queries, references, sources):
    """
    外部 Agent 模式：调用外部 Agent API 收集评估数据（多线程并发）。

    和 run_rag_collection 的区别：
    - 不做本地文档检索，直接把问题发给外部 Agent
    - Agent 返回回答和引用文档（contexts）
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    max_workers = Config.MAX_WORKERS
    total = len(queries)
    logger.info(f"[2/5] 调用外部 Agent ({total} 条, {max_workers} 线程)...")

    def process_query(idx, query, reference, source=""):
        """处理单条查询：调用外部 Agent"""
        try:
            result_data = agent_client.query(query)
            result = {
                "user_input": query,
                "retrieved_contexts": result_data["contexts"],
                "response": result_data["answer"],
                "reference": reference,
                "source": source,
            }
            manager.save_result(query, result, status="success")
            return idx, result, None
        except Exception as e:
            error_msg = str(e)
            logger.error(f"查询失败 [{idx}]: {error_msg[:100]}")
            manager.save_result(
                query,
                {"user_input": query, "reference": reference, "source": source},
                status="failed", error=error_msg,
            )
            return idx, None, error_msg

    completed = 0
    failed = 0
    start_time = time.time()

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_query, i, q, r, s): i
                for i, (q, r, s) in enumerate(zip(queries, references, sources))
            }
            for future in as_completed(futures):
                try:
                    idx, result, error = future.result()
                except Exception as e:
                    idx = futures[future]
                    result = None
                    error = str(e)
                    logger.error(f"线程异常: {e}")

                completed += 1
                _log_progress(completed, total, start_time, result, error,
                              idx, queries)

                if not result:
                    failed += 1
    except KeyboardInterrupt:
        logger.warning("用户中断 (Ctrl+C)! 正在保存已完成的结果...")
        return

    manager.flush()


def run_retrieval_collection(retrieval_client, rag, manager, queries, references, sources):
    """
    混合模式：外部召回接口检索文档 + 本地 LLM 生成回答。

    流程：问题 → 调外部召回接口拿文档 → 本地 LLM 基于文档生成回答
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    max_workers = Config.MAX_WORKERS
    total = len(queries)
    logger.info(f"[2/5] 外部召回 + 本地生成 ({total} 条, {max_workers} 线程)...")

    def process_query(idx, query, reference, source=""):
        """处理单条查询：外部检索 + 本地生成"""
        try:
            # 1. 调外部召回接口，获取相关文档
            relevant_docs = retrieval_client.retrieve(query, top_k=3)

            # 如果外部接口没返回文档，回退到本地检索
            if not relevant_docs:
                relevant_docs = rag.get_most_relevant_docs(query)

            # 2. 本地 LLM 基于文档生成回答
            response = rag.generate_answer(query, relevant_docs)

            result = {
                "user_input": query,
                "retrieved_contexts": relevant_docs,
                "response": response,
                "reference": reference,
                "source": source,
            }
            manager.save_result(query, result, status="success")
            return idx, result, None
        except Exception as e:
            error_msg = str(e)
            logger.error(f"查询失败 [{idx}]: {error_msg[:100]}")
            manager.save_result(
                query,
                {"user_input": query, "reference": reference, "source": source},
                status="failed", error=error_msg,
            )
            return idx, None, error_msg

    completed = 0
    failed = 0
    start_time = time.time()

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(process_query, i, q, r, s): i
                for i, (q, r, s) in enumerate(zip(queries, references, sources))
            }
            for future in as_completed(futures):
                try:
                    idx, result, error = future.result()
                except Exception as e:
                    idx = futures[future]
                    result = None
                    error = str(e)
                    logger.error(f"线程异常: {e}")

                completed += 1
                _log_progress(completed, total, start_time, result, error,
                              idx, queries)

                if not result:
                    failed += 1
    except KeyboardInterrupt:
        logger.warning("用户中断 (Ctrl+C)! 正在保存已完成的结果...")
        return

    manager.flush()


def run_ragas_evaluation(dataset, api_key):
    """执行 RAGAS 评估，返回 (result, summary_dict, details)。

    Args:
        dataset: 评估数据列表（list of dict），会被转为 EvaluationDataset。
        api_key: 千帆 API Key。
    """
    logger.info(f"[4/5] 执行 RAGAS 评估 ({len(dataset)} 条数据)...")

    # 把 list 转为 RAGAS 的 EvaluationDataset 对象
    evaluation_dataset = EvaluationDataset.from_list(dataset)

    llm = ChatOpenAI(
        model=Config.LLM_MODEL,
        api_key=api_key,
        base_url=Config.QIANFAN_BASE_URL,
        timeout=Config.API_TIMEOUT,
        max_retries=Config.MAX_RETRIES,
    )
    evaluator_llm = LangchainLLMWrapper(llm)

    metrics = [LLMContextRecall(), Faithfulness(), FactualCorrectness()]
    logger.info(f"评估指标: {[m.name for m in metrics]}")
    logger.info(f"评估 LLM: {Config.LLM_MODEL} (千帆 API)")

    result = evaluate(dataset=evaluation_dataset, metrics=metrics, llm=evaluator_llm)

    # 提取详细结果和摘要
    details = []
    if hasattr(result, 'to_pandas'):
        df = result.to_pandas()
        details = df.to_dict(orient="records")

    # RAGAS 会丢掉 source 等自定义字段，这里合并回去
    source_map = {}
    for i, item in enumerate(dataset):
        key = item.get("user_input", f"idx_{i}")
        source_map[key] = item.get("source", "")
    for d in details:
        q = d.get("user_input", "")
        if q in source_map:
            d["source"] = source_map[q]

    # 解析摘要分数
    summary_dict = _extract_summary(result, metrics)

    return result, summary_dict, details


def _extract_summary(result, metrics):
    """从 RAGAS 结果对象中提取指标摘要。"""
    summary_dict = {}

    # 方式1: 直接从结果对象获取
    for m in metrics:
        try:
            val = result.get(m.name) if hasattr(result, 'get') else None
            if val is None and hasattr(result, '__getitem__'):
                try:
                    val = result[m.name]
                except (KeyError, TypeError):
                    pass
            if val is not None:
                summary_dict[m.name] = float(val)
        except Exception:
            pass

    # 方式2: 从字符串中正则提取
    if not summary_dict:
        result_str = str(result)
        for match in re.finditer(r"'(\w[^']+)':\s*([\d.]+)", result_str):
            summary_dict[match.group(1)] = float(match.group(2))

    return summary_dict


def save_reports(manager, output_dir, summary_dict, details, stats):
    """保存评估报告（JSON + HTML）。"""
    try:
        # JSON 报告
        report = {
            "summary": summary_dict,
            "details": details,
            "stats": stats,
        }
        manager.save_report(report)
        logger.info("JSON 报告: output/evaluation_report.json")

        # HTML 报告
        from ragas_quickstart.report_generator import generate_html_report
        html_path = generate_html_report(
            output_dir=output_dir,
            summary=summary_dict,
            details=details,
            stats=stats,
        )
        logger.info(f"HTML 报告: {html_path}")
    except Exception as e:
        import traceback
        logger.error(f"保存报告失败: {e}")
        traceback.print_exc()


# ============================================================
# 主评估流程
# ============================================================

def run_evaluation(documents, queries, references, max_samples=None, fresh=False, sources=None):
    """
    执行完整的 RAG 评估流程（5个步骤）。

    步骤:
      [1/5] 初始化 RAG 系统并加载文档
      [2/5] 运行 RAG 收集评估数据（多线程）
      [3/5] 收集所有成功结果
      [4/5] 执行 RAGAS 评估
      [5/5] 保存报告
    """
    Config.reload()

    api_key = Config.QIANFAN_API_KEY
    if not api_key:
        logger.error("请设置环境变量 QIANFAN_API_KEY")
        return

    if not queries:
        logger.error("没有找到任何查询数据")
        return
    if not documents:
        logger.error("没有找到任何知识库文档")
        return

    # 限制评估条数
    if max_samples and max_samples < len(queries):
        queries = queries[:max_samples]
        references = references[:max_samples]
        if sources:
            sources = sources[:max_samples]
        logger.info(f"限制评估前 {max_samples} 条")

    from ragas_quickstart.result_manager import ResultManager

    output_dir = os.path.join(os.getcwd(), Config.OUTPUT_DIR)
    manager = ResultManager(output_dir=output_dir)

    # 清除旧结果
    if fresh:
        logger.info("清除旧结果，从头开始...")
        for f in [manager.results_file, manager.success_file, manager.failed_file, manager.report_file]:
            if os.path.exists(f):
                os.remove(f)
        manager = ResultManager(output_dir=output_dir)

    # --- [1/5] 初始化 RAG 或外部 Agent ---
    use_external_agent = bool(Config.AGENT_API_URL)
    use_external_retrieval = bool(Config.RETRIEVAL_API_URL)
    rag = None
    agent_client = None
    retrieval_client = None

    if use_external_agent:
        # 模式1: 完整外部 Agent（回答+文档都由外部返回）
        from ragas_quickstart.agent_client import AgentClient
        logger.info("[1/5] 使用外部 Agent 模式（回答+文档都来自外部）...")
        agent_client = AgentClient()
        logger.info(f"Agent API: {Config.AGENT_API_URL}")
    elif use_external_retrieval:
        # 模式2: 外部召回 + 本地生成（文档来自外部接口，回答用本地LLM）
        from ragas_quickstart.retrieval_client import RetrievalClient
        logger.info("[1/5] 使用外部召回接口 + 本地 LLM 生成模式...")
        retrieval_client = RetrievalClient()
        logger.info(f"召回接口: {Config.RETRIEVAL_API_URL}")
        # 本地 LLM 用于生成回答
        rag = RAG()
        rag.load_documents(documents)  # 本地文档仅用于 embedding 初始化
        logger.info(f"已加载 {len(documents)} 篇本地文档（备用）")
    else:
        # 模式3: 纯本地 RAG（检索+生成都在本地）
        logger.info("[1/5] 初始化 RAG 系统并加载文档...")
        rag = RAG()
        rag.load_documents(documents)
        logger.info(f"已加载 {len(documents)} 篇知识库文档")

    # 断点续跑：过滤出需要处理的查询
    stats = manager.get_stats()
    if stats["total"] > 0:
        logger.info(f"[断点续跑] 已有结果: {stats['success']} 成功, {stats['failed']} 失败")

    pending_queries, pending_references, pending_sources, skipped = \
        _filter_pending(queries, references, sources, manager)

    if skipped > 0:
        logger.info(f"跳过已成功的 {skipped} 条，需要处理 {len(pending_queries)} 条")

    # --- [2/5] 运行 RAG ---
    if not pending_queries:
        logger.info("所有查询已完成！直接使用已有结果进行评估。")
    else:
        if use_external_agent:
            run_agent_collection(agent_client, manager, pending_queries, pending_references, pending_sources)
        elif use_external_retrieval:
            run_retrieval_collection(retrieval_client, rag, manager, pending_queries, pending_references, pending_sources)
        else:
            run_rag_collection(rag, manager, pending_queries, pending_references, pending_sources)

    # --- [3/5] 收集结果 ---
    logger.info("[3/5] 收集评估数据...")
    all_success = manager.get_all_success_results()
    dataset = [
        {
            "user_input": r["user_input"],
            "retrieved_contexts": r["retrieved_contexts"],
            "response": r["response"],
            "reference": r["reference"],
            "source": r.get("source", ""),
        }
        for r in all_success
    ]

    final_stats = manager.get_stats()
    logger.info(f"成功: {final_stats['success']} 条")
    if final_stats["failed"] > 0:
        logger.warning(f"失败: {final_stats['failed']} 条 (详见 output/failed.json)")
        logger.info("提示: 重新运行 python run.py 会自动重试失败的查询")

    if not dataset:
        logger.error("没有成功的数据，无法进行 RAGAS 评估")
        return

    # 导出 CSV 和 Excel
    try:
        manager.export_csv()
        manager.export_excel()
    except Exception as e:
        logger.warning(f"导出 CSV/Excel 失败: {e}")

    # --- [4/5] RAGAS 评估 ---
    evaluation_dataset = EvaluationDataset.from_list(dataset)
    result, summary_dict, details = run_ragas_evaluation(dataset, api_key)

    # --- [5/5] 输出结果 ---
    logger.info("[5/5] 评估结果:")
    print("-" * 50)
    print(result)
    print("-" * 50)

    # 打印详细结果表格
    if details:
        import pandas as pd
        df = pd.DataFrame(details)
        print("\n详细评估结果:")
        print(df.to_string(index=False))

    # 保存报告
    save_reports(manager, output_dir, summary_dict, details, final_stats)

    # 打印结果文件列表
    _print_result_files(final_stats)


def _filter_pending(queries, references, sources, manager):
    """过滤出尚未完成的查询（断点续跑）。"""
    pending_q = []
    pending_r = []
    pending_s = []
    skipped = 0

    for i, (q, r) in enumerate(zip(queries, references)):
        if manager.is_completed(q):
            skipped += 1
        else:
            pending_q.append(q)
            pending_r.append(r)
            pending_s.append(sources[i] if sources and i < len(sources) else "")

    return pending_q, pending_r, pending_s, skipped


def _print_result_files(stats):
    """打印结果文件列表。"""
    print(f"\n  结果文件:")
    print(f"    output/results.json          - 全部结果 (JSON)")
    print(f"    output/results.csv           - 全部结果 (CSV)")
    print(f"    output/results.xlsx          - 全部结果 (Excel)")
    print(f"    output/success.json          - 成功的结果")
    if stats["failed"] > 0:
        print(f"    output/failed.json           - 失败的结果")
    print(f"    output/evaluation_report.json - 评估报告 (JSON)")
    print(f"    output/report.html           - 评估报告 (HTML, 浏览器打开)")
    print(f"    logs/                        - 运行日志")
    print("\n" + "=" * 60)
    print("评估完成!")
    print("=" * 60)


# ============================================================
# 入口函数
# ============================================================

def main():
    """程序入口：解析参数 → 加载数据 → 执行评估。"""
    load_dotenv()
    Config.reload()

    print("=" * 60)
    print("RAGAS Quickstart - RAG 评估框架")
    print(f"LLM: {Config.LLM_MODEL} (千帆 API)")
    print(f"并发: {Config.MAX_WORKERS} 线程 | 超时: {Config.API_TIMEOUT}s | 重试: {Config.MAX_RETRIES} 次")
    print("=" * 60)

    # 解析参数
    args = parse_args()

    if args.help:
        print(HELP_TEXT)
        return

    # 加载数据
    documents, queries, references, sources = load_data(args)

    # 执行评估
    run_evaluation(
        documents=documents,
        queries=queries,
        references=references,
        max_samples=args.max,
        fresh=args.fresh,
        sources=sources,
    )


if __name__ == "__main__":
    main()
