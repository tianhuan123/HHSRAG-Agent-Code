#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
from datetime import datetime
import os
from loguru import logger as _logger
from Option.Config2 import default_config

# 全局变量，设置打印日志的级别，初始值为 "INFO"
_print_level = "INFO"


# 定义函数，用于设置日志级别并配置日志记录的相关参数
def define_log_level(print_level="INFO", logfile_level="DEBUG", name: str = None):
    """Adjust the log level to above level"""
    # 使用 global 关键字声明要修改全局变量 _print_level
    global _print_level
    _print_level = print_level

    # 获取当前日期和时间
    current_date = datetime.now()
    # 格式化日期和时间为字符串
    formatted_date = current_date.strftime("%Y%m%d%H%M%S")

    # 根据传入的 name 参数确定日志目录和日志文件名
    if name:
        log_dir = os.path.join(name, "Logs")
        os.makedirs(log_dir, exist_ok=True)  # 确保目录存在
        log_name = os.path.join(log_dir, f"{formatted_date}.log")
    else:
        log_name = f"Logs/{formatted_date}.log"

    # 移除之前添加的所有日志处理器
    _logger.remove()
    # 添加一个将日志输出到标准错误流（控制台）的处理器，并设置其日志级别为 print_level
    _logger.add(sys.stderr, level=print_level)
    # 添加一个将日志写入到指定文件的处理器，并设置其日志级别为 logfile_level
    _logger.add(f"{log_name}", level=logfile_level)

    # 返回配置好的日志记录器
    return _logger


# 调用 define_log_level 函数配置日志记录器，并传入根据默认配置生成的日志目录和名称
logger = define_log_level(name=os.path.join(default_config.working_dir, default_config.exp_name))


# 定义函数，用于记录大语言模型（LLM）流式输出的日志
def log_llm_stream(msg):
    _llm_stream_log(msg)


# 定义函数，用于设置记录 LLM 流式输出日志的函数
def set_llm_stream_logfunc(func):
    global _llm_stream_log
    _llm_stream_log = func


# 定义内部函数，用于实际记录 LLM 流式输出的日志
def _llm_stream_log(msg):
    # 检查当前的打印日志级别是否为 "INFO"，如果是则打印日志信息
    if _print_level in ["INFO"]:
        print(msg, end="")