#!/usr/bin/env python
# 这是一个shebang行，指定了用于执行该脚本的Python解释器路径，通常用于在类Unix系统中直接运行脚本

# 从自定义模块Core.Provider.OpenaiApi中导入OpenAILLM类
# 推测OpenAILLM类可能是用于与OpenAI API进行交互，处理与OpenAI相关的大语言模型操作
from Core.Provider.OpenaiApi import OpenAILLM
from Core.Provider.OpenaiApi import OPEN_LLM


# 注释掉了从Core.Provider.ollama_api导入OllamaLLM类的语句
# 推测OllamaLLM类可能是用于与Ollama相关的操作，可能是与Ollama的大语言模型进行交互
 #from Core.Provider.ollama_api import OllamaLLM

# __all__是一个特殊的变量，用于指定在使用`from module import *`语句时应该导入的名称列表
__all__ = [
    "OpenAILLM",
    "OPEN_LLM",
]