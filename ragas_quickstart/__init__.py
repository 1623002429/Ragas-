"""
RAGAS Quickstart - RAG 评估框架

一个基于 RAGAS 的 RAG 系统评估工具，使用百度千帆 API (DeepSeek-V3.2)。

核心模块：
  - config.py           配置管理（模型、超时、并发等，从 .env 读取）
  - log_config.py       日志系统（控制台 + 文件双输出）
  - rag.py              RAG 系统（文档向量化 + 检索 + 回答生成）
  - evaluate.py         评估主脚本（调度整个评估流程）
  - file_loader.py      多格式文件加载器（txt/word/excel/csv）
  - result_manager.py   结果管理（断点续跑 + 成功/失败区分 + CSV/Excel导出）
  - testset_generator.py LLM 自动出题模块
  - report_generator.py HTML 报告生成器

快速开始:
  1. 把数据文件放到 data/ 文件夹
  2. 在 .env 中配置 QIANFAN_API_KEY
  3. 运行: python run.py
"""

__version__ = "1.0.0"

# 延迟导入，避免循环依赖
def __getattr__(name):
    if name == "RAG":
        from ragas_quickstart.rag import RAG
        return RAG
    if name == "Config":
        from ragas_quickstart.config import Config
        return Config
    if name in ("run_evaluation", "main"):
        from ragas_quickstart.evaluate import run_evaluation, main
        return run_evaluation if name == "run_evaluation" else main
    raise AttributeError(f"module 'ragas_quickstart' has no attribute '{name}'")

__all__ = ["RAG", "run_evaluation", "main", "Config"]
