"""推理策略基类。

所有策略必须实现 reason() 方法，返回预测答案。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from cot_reasoning.data.aqua import AQuASample
from cot_reasoning.llm.client import LLMClient


class BaseStrategy(ABC):
    """推理策略基类。"""

    def __init__(
        self,
        client: LLMClient,
        few_shot_examples: Optional[List[AQuASample]] = None,
    ):
        self.client = client
        self.few_shot_examples = few_shot_examples or []

    @abstractmethod
    def reason(self, sample: AQuASample) -> str:
        """对单个样本进行推理，返回预测答案 (A/B/C/D/E)。

        Args:
            sample: AQuA 样本

        Returns:
            预测答案 (单个字母 A-E)
        """
        ...

    def _build_prompt(self, sample: AQuASample, include_answer: bool = True) -> str:
        """构建包含 few-shot 示例的提示词。"""
        from cot_reasoning.data.aqua import format_prompt

        parts = []
        for ex in self.few_shot_examples:
            parts.append(format_prompt(ex, include_rationale=True))

        parts.append(format_prompt(sample, include_rationale=not include_answer))

        return "\n\n".join(parts)
