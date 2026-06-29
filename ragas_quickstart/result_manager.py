"""
结果管理模块

负责：
1. 每条查询的结果保存（断点续跑）
2. 区分成功/失败的查询
3. 中断后重新运行时，自动跳过已成功的，重试失败的
4. 批量 flush 优化性能（定时写文件，不是每条都写）
5. 结果导出为 Excel/CSV

结果文件结构：
  output/
  ├── results.json          # 所有结果（成功+失败）
  ├── success.json          # 仅成功的结果
  ├── failed.json           # 仅失败的结果
  ├── evaluation_report.json # RAGAS 评估结果
  ├── results.csv           # CSV 导出
  └── results.xlsx          # Excel 导出
"""

import json
import os
import threading
import time
from datetime import datetime

from ragas_quickstart.log_config import logger


class ResultManager:
    """管理评估结果的保存、加载和断点续跑。"""

    # 批量 flush 间隔（秒）
    FLUSH_INTERVAL = 5.0
    # 批量 flush 条数阈值
    FLUSH_THRESHOLD = 10

    def __init__(self, output_dir: str = "output"):
        self.output_dir = output_dir
        self.results_file = os.path.join(output_dir, "results.json")
        self.success_file = os.path.join(output_dir, "success.json")
        self.failed_file = os.path.join(output_dir, "failed.json")
        self.report_file = os.path.join(output_dir, "evaluation_report.json")

        os.makedirs(output_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._results = {}
        self._dirty_count = 0  # 自上次 flush 以来的变更数
        self._last_flush_time = time.time()

        self._load_existing()

    def _query_hash(self, query: str) -> str:
        import hashlib
        return hashlib.md5(query.encode("utf-8")).hexdigest()

    def _load_existing(self):
        """加载已有结果文件，用于断点续跑。"""
        if os.path.exists(self.results_file):
            try:
                with open(self.results_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        h = self._query_hash(item.get("user_input", ""))
                        self._results[h] = item
                elif isinstance(data, dict):
                    self._results = data
                logger.info(f"[断点续跑] 加载已有结果: {len(self._results)} 条")
            except Exception as e:
                logger.warning(f"[断点续跑] 加载已有结果失败: {e}")
                self._results = {}

    def is_completed(self, query: str) -> bool:
        h = self._query_hash(query)
        if h not in self._results:
            return False
        return self._results[h].get("status") == "success"

    def save_result(self, query: str, result: dict, status: str = "success", error: str = ""):
        """保存单条查询结果（批量 flush 优化）。"""
        h = self._query_hash(query)

        entry = {
            "user_input": result.get("user_input", query),
            "retrieved_contexts": result.get("retrieved_contexts", []),
            "response": result.get("response", ""),
            "reference": result.get("reference", ""),
            "source": result.get("source", ""),
            "status": status,
            "error": error,
            "timestamp": datetime.now().isoformat(),
        }

        with self._lock:
            self._results[h] = entry
            self._dirty_count += 1

            # 达到阈值或时间间隔时 flush
            now = time.time()
            if (self._dirty_count >= self.FLUSH_THRESHOLD or
                    now - self._last_flush_time >= self.FLUSH_INTERVAL):
                self._flush()
                self._dirty_count = 0
                self._last_flush_time = now

    def flush(self):
        """强制 flush 到文件（程序结束时调用）。"""
        with self._lock:
            self._flush()

    def _flush(self):
        """把结果写入文件。"""
        all_results = list(self._results.values())
        success_results = [r for r in all_results if r.get("status") == "success"]
        failed_results = [r for r in all_results if r.get("status") == "failed"]

        for filepath, data in [
            (self.results_file, all_results),
            (self.success_file, success_results),
            (self.failed_file, failed_results),
        ]:
            try:
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            except Exception as e:
                logger.error(f"写入文件失败 {filepath}: {e}")

    def get_all_success_results(self) -> list[dict]:
        return [r for r in self._results.values() if r.get("status") == "success"]

    def get_stats(self) -> dict:
        all_results = list(self._results.values())
        success = [r for r in all_results if r.get("status") == "success"]
        failed = [r for r in all_results if r.get("status") == "failed"]
        return {
            "total": len(all_results),
            "success": len(success),
            "failed": len(failed),
        }

    def save_report(self, report: dict):
        with open(self.report_file, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    def export_csv(self, filepath: str = None):
        """导出结果为 CSV 文件。"""
        import csv

        if filepath is None:
            filepath = os.path.join(self.output_dir, "results.csv")

        all_results = list(self._results.values())
        with open(filepath, "w", encoding="utf-8-sig", newline="") as f:
            if not all_results:
                return
            writer = csv.DictWriter(f, fieldnames=[
                "source", "user_input", "response", "reference",
                "status", "error", "timestamp",
            ])
            writer.writeheader()
            for r in all_results:
                row = {
                    "source": r.get("source", ""),
                    "user_input": r.get("user_input", ""),
                    "response": r.get("response", ""),
                    "reference": r.get("reference", ""),
                    "status": r.get("status", ""),
                    "error": r.get("error", ""),
                    "timestamp": r.get("timestamp", ""),
                }
                writer.writerow(row)
        logger.info(f"CSV 导出: {filepath}")

    def export_excel(self, filepath: str = None):
        """导出结果为 Excel 文件。"""
        import pandas as pd

        if filepath is None:
            filepath = os.path.join(self.output_dir, "results.xlsx")

        all_results = list(self._results.values())
        if not all_results:
            return

        df = pd.DataFrame(all_results)
        # 选择和排序列
        cols = ["source", "user_input", "response", "reference", "status", "error", "timestamp"]
        df = df[[c for c in cols if c in df.columns]]
        df.to_excel(filepath, index=False, engine="openpyxl")
        logger.info(f"Excel 导出: {filepath}")
