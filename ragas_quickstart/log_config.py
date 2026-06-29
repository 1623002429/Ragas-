"""
日志模块

提供统一的日志记录，支持控制台 + 文件双输出。
日志文件保存在 logs/ 目录下，文件名带时间戳。

日志级别可在 .env 中通过 LOG_LEVEL 配置：
  DEBUG  - 最详细，包括调试信息
  INFO   - 常规信息（默认）
  WARNING - 警告
  ERROR  - 错误
"""

import logging
import os
import sys
from datetime import datetime

from ragas_quickstart.config import Config


def setup_logger(name: str = "ragas", level: str = None) -> logging.Logger:
    """
    设置日志记录器。

    Args:
        name: 日志记录器名称。
        level: 日志级别，默认从 Config.LOG_LEVEL 读取。

    Returns:
        配置好的 Logger 对象。
    """
    logger = logging.getLogger(name)

    # 避免重复添加 handler
    if logger.handlers:
        return logger

    # 日志级别：优先用传入参数，其次用 Config 配置
    log_level = level or Config.LOG_LEVEL
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    # 日志格式：时间 [级别] 消息
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出（保存到 logs/ 目录）
    log_dir = os.path.join(os.getcwd(), "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"ragas_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


# 模块加载时创建全局 logger 实例
logger = setup_logger()
