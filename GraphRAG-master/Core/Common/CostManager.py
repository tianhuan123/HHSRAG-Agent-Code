# -*- coding: utf-8 -*-
"""
@Time    : 2024/11/01 01:02
@File    : CostManager.py
@Desc    : Refer to the MetaGPT https://github.com/geekan/MetaGPT/blob/main/metagpt/utils/cost_manager.py
"""

import re
from typing import NamedTuple

from pydantic import BaseModel

from Core.Common.Logger import logger
from Core.Utils.TokenCounter import FIREWORKS_GRADE_TOKEN_COSTS, TOKEN_COSTS

# 定义一个名为 Costs 的具名元组，用于存储成本相关的信息
class Costs(NamedTuple):
    total_prompt_tokens: int  # 总的提示词 token 数量
    total_completion_tokens: int  # 总的完成词 token 数量
    total_cost: float  # 总成本
    total_budget: float  # 总预算


# 定义一个成本管理器基类 CostManager，用于计算使用接口的开销
class CostManager(BaseModel):
    """Calculate the overhead of using the interface."""

    total_prompt_tokens: int = 0  # 总的提示词 token 数量，初始值为 0
    total_completion_tokens: int = 0  # 总的完成词 token 数量，初始值为 0
    total_budget: float = 0  # 总预算，初始值为 0
    max_budget: float = 10.0  # 最大预算，默认值为 10.0
    total_cost: float = 0  # 总成本，初始值为 0
    token_costs: dict[str, dict[str, float]] = TOKEN_COSTS  # 不同模型的 token 成本字典
    stage_costs: list[Costs] = []  # 存储每个阶段成本信息的列表

    def update_cost(self, prompt_tokens, completion_tokens, model):
        """
        Update the total cost, prompt tokens, and completion tokens.

        用于更新总成本、提示词 token 数量和完成词 token 数量。

        Args:
        prompt_tokens (int): The number of tokens used in the prompt. 提示词中使用的 token 数量
        completion_tokens (int): The number of tokens used in the completion. 完成词中使用的 token 数量
        model (str): The model used for the API call. 用于 API 调用的模型名称
        """
        if prompt_tokens + completion_tokens == 0 or not model:
            return
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        if model not in self.token_costs:
            logger.warning(f"Model {model} not found in TOKEN_COSTS.")
            return

        cost = (
            prompt_tokens * self.token_costs[model]["prompt"]
            + completion_tokens * self.token_costs[model]["completion"]
        ) / 1000
        self.total_cost += cost
        logger.info(
            f"Total running cost: ${self.total_cost:.3f} | Max budget: ${self.max_budget:.3f} | "
            f"Current cost: ${cost:.3f}, prompt_tokens: {prompt_tokens}, completion_tokens: {completion_tokens}"
        )

    def get_total_prompt_tokens(self):
        """
        Get the total number of prompt tokens.

        获取总的提示词 token 数量。

        Returns:
        int: The total number of prompt tokens. 总的提示词 token 数量
        """
        return self.total_prompt_tokens

    def get_total_completion_tokens(self):
        """
        Get the total number of completion tokens.

        获取总的完成词 token 数量。

        Returns:
        int: The total number of completion tokens. 总的完成词 token 数量
        """
        return self.total_completion_tokens

    def get_total_cost(self):
        """
        Get the total cost of API calls.

        获取 API 调用的总成本。

        Returns:
        float: The total cost of API calls. API 调用的总成本
        """
        return self.total_cost

    def get_costs(self) -> Costs:
        """Get all costs"""
        # 获取所有的成本信息并以 Costs 具名元组的形式返回
        return Costs(self.total_prompt_tokens, self.total_completion_tokens, self.total_cost, self.total_budget)

    def set_stage_cost(self):
        """Set the cost of the current stage."""
        # 将当前的成本信息添加到阶段成本列表中
        self.stage_costs.append(self.get_costs())

    def get_last_stage_cost(self) -> Costs:
        """Get the cost of the last stage."""

        current_cost = self.get_costs()

        if len(self.stage_costs) == 0:
            last_cost = Costs(0, 0, 0, 0)
        else:
            last_cost = self.stage_costs[-1]

        last_stage_cost = Costs(
            current_cost.total_prompt_tokens - last_cost.total_prompt_tokens,
            current_cost.total_completion_tokens - last_cost.total_completion_tokens,
            current_cost.total_cost - last_cost.total_cost,
            current_cost.total_budget - last_cost.total_budget
        )

        self.set_stage_cost()

        return last_stage_cost


# 定义一个 TokenCostManager 类，继承自 CostManager，用于处理自托管的开放大语言模型（认为免费）
class TokenCostManager(CostManager):
    """open llm model is self-host, it's free and without cost"""

    def update_cost(self, prompt_tokens, completion_tokens, model):
        """
        Update the total cost, prompt tokens, and completion tokens.

        用于更新总成本、提示词 token 数量和完成词 token 数量（对于自托管模型，不计算成本）。

        Args:
        prompt_tokens (int): The number of tokens used in the prompt. 提示词中使用的 token 数量
        completion_tokens (int): The number of tokens used in the completion. 完成词中使用的 token 数量
        model (str): The model used for the API call. 用于 API 调用的模型名称
        """
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        logger.info(f"prompt_tokens: {prompt_tokens}, completion_tokens: {completion_tokens}")


# 定义一个 FireworksCostManager 类，继承自 CostManager，用于处理 Fireworks 模型的成本计算
class FireworksCostManager(CostManager):
    def model_grade_token_costs(self, model: str) -> dict[str, float]:
        def _get_model_size(model: str) -> float:
            size = re.findall(".*-([0-9.]+)b", model)
            size = float(size[0]) if len(size) > 0 else -1
            return size

        if "mixtral-8x7b" in model:
            token_costs = FIREWORKS_GRADE_TOKEN_COSTS["mixtral-8x7b"]
        else:
            model_size = _get_model_size(model)
            if 0 < model_size <= 16:
                token_costs = FIREWORKS_GRADE_TOKEN_COSTS["16"]
            elif 16 < model_size <= 80:
                token_costs = FIREWORKS_GRADE_TOKEN_COSTS["80"]
            else:
                token_costs = FIREWORKS_GRADE_TOKEN_COSTS["-1"]
        return token_costs

    def update_cost(self, prompt_tokens: int, completion_tokens: int, model: str):
        """
        Refs to `https://app.fireworks.ai/pricing` **Developer pricing**
        Update the total cost, prompt tokens, and completion tokens.

        参考 `https://app.fireworks.ai/pricing` 的开发者定价，用于更新总成本、提示词 token 数量和完成词 token 数量。

        Args:
        prompt_tokens (int): The number of tokens used in the prompt. 提示词中使用的 token 数量
        completion_tokens (int): The number of tokens used in the completion. 完成词中使用的 token 数量
        model (str): The model used for the API call. 用于 API 调用的模型名称
        """
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens

        token_costs = self.model_grade_token_costs(model)
        cost = (prompt_tokens * token_costs["prompt"] + completion_tokens * token_costs["completion"]) / 1000000
        self.total_cost += cost
        logger.info(
            f"Total running cost: ${self.total_cost:.4f}"
            f"Current cost: ${cost:.4f}, prompt_tokens: {prompt_tokens}, completion_tokens: {completion_tokens}"
        )