"""检索增强 CoT 策略 (IRCoT)。

参考: Interleaving Retrieval with Chain-of-Thought Reasoning
- 从大盘检索池中为每道题检索最相似的 few-shot 示例
- 基于检索结果动态构建 prompt

检索源: AQuA 数据集中的所有样本（排除当前 query 本身避免答案泄漏）
检索算法: Jaccard 关键词重叠（可切换为 BM25 / dense embedding）
"""

from __future__ import annotations

import logging
from typing import List, Optional

from cot_reasoning.data.aqua import AQuASample, extract_answer
from cot_reasoning.llm.client import LLMClient
from cot_reasoning.strategies.base import BaseStrategy

logger = logging.getLogger(__name__)


class RAGCoTStrategy(BaseStrategy):
    """检索增强 CoT 策略。

    检索池 vs few-shot 示例:
    - retrieval_pool: 所有可检索的样本（通常 = 整个数据集，~250 条）
    - few_shot_examples: 固定附加的 few-shot 示例（可选，与检索结果合并）
    - top_k: 每次检索返回的最相似样本数
    - max_few_shot: 最终放入 prompt 的 few-shot 示例数量上限

    注意: 检索时会自动排除当前 query 自身，避免答案泄漏。
    """

    def __init__(
        self,
        client: LLMClient,
        few_shot_examples: Optional[List[AQuASample]] = None,
        retrieval_pool: Optional[List[AQuASample]] = None,
        top_k: int = 3,
        max_few_shot: int = 3,
        retriever: str = "jaccard",
    ):
        super().__init__(client, few_shot_examples)
        self.retrieval_pool = retrieval_pool or []  # 大盘检索池
        self.top_k = top_k
        self.max_few_shot = max_few_shot
        self.retriever = retriever

        if not self.retrieval_pool:
            logger.warning(
                "retrieval_pool is empty — RAG will fall back to fixed few-shot examples only. "
                "Pass retrieval_pool=samples in main.py to enable retrieval."
            )

    def reason(self, sample: AQuASample) -> str:
        """执行检索增强 CoT。

        1. 从 retrieval_pool 中检索 top_k 个最相关示例（排除 sample 自身）
        2. 合并固定 few_shot_examples + 检索结果
        3. 控制总数量不超过 max_few_shot
        4. 构建 prompt → LLM 推理
        """
        # 检索（排除当前 sample）
        retrieved = self._retrieve(sample, exclude=sample)

        # 合并: 固定示例 + 检索结果，截断到 max_few_shot
        combined = list(self.few_shot_examples) + retrieved
        combined = combined[: self.max_few_shot]

        # 临时替换 few_shot_examples 来复用 _build_prompt
        original_examples = self.few_shot_examples
        self.few_shot_examples = combined

        prompt = self._build_prompt(sample, include_answer=True)

        # 恢复
        self.few_shot_examples = original_examples

        response = self.client.chat(prompt)
        answer = extract_answer(response)
        return answer if answer else "?"

    def _retrieve(
        self,
        query: AQuASample,
        exclude: Optional[AQuASample] = None,
    ) -> List[AQuASample]:
        """从检索池中检索 top_k 个与 query 最相似的样本。

        Args:
            query: 当前要推理的样本
            exclude: 需要排除的样本（通常是 query 自身，避免答案泄漏）

        Returns:
            相似度最高的 top_k 个样本
        """
        if not self.retrieval_pool:
            return []

        query_words = set(query.question.lower().split())

        scored = []
        for ex in self.retrieval_pool:
            # 排除当前 query 自身
            if exclude is not None and ex is exclude:
                continue
            # 排除已经在固定 few_shot 中的
            if ex in self.few_shot_examples:
                continue

            ex_words = set(ex.question.lower().split())
            intersection = query_words & ex_words
            union = query_words | ex_words

            if not union:
                score = 0.0
            else:
                # Jaccard 相似度
                score = len(intersection) / len(union)

                # 加分: 共享数字（数学题中数字是关键特征）
                query_nums = {w for w in query_words if w.replace(".", "").replace(",", "").isdigit()}
                ex_nums = {w for w in ex_words if w.replace(".", "").replace(",", "").isdigit()}
                if query_nums:
                    num_overlap = len(query_nums & ex_nums) / len(query_nums)
                    score += 0.2 * num_overlap  # 数字匹配额外加分

            scored.append((score, ex))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [ex for _, ex in scored[: self.top_k]]
