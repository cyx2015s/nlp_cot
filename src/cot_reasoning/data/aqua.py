"""AQuA-RAT 数据集加载。

AQuA (Algebra Question Answering) — DeepMind 的代数应用题数据集。
来源: https://github.com/deepmind/AQuA
HF: deepmind/aqua_rat  (推荐通过 HuggingFace datasets 加载)

每个样本:
- question: str (数学问题文本)
- options: List[str] (5 个选项 A-E)
- correct: str (正确答案, 如 "E")
- rationale: str (人工标注的推理过程)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class AQuASample:
    """AQuA 数据集的一个样本。"""

    question: str
    options: List[str]               # ["A) ...", "B) ...", ...]
    correct: str                     # "A" | "B" | "C" | "D" | "E"
    rationale: str = ""              # 人工标注的推理过程 (用于 few-shot)
    raw: Dict[str, Any] = field(default_factory=dict)


def load_aqua(
    path: str = "",
    split: str = "test",
    max_samples: Optional[int] = None,
) -> List[AQuASample]:
    """加载 AQuA-RAT 数据集。

    优先从 HuggingFace datasets 加载；如失败则尝试本地 JSON。
    AQuA 仅一个 split (通常都是用全部 ~254 条做 test，或手划分 train/test)。

    Args:
        path: 本地 JSON 路径 (留空则从 HF 加载)
        split: "train" 或 "test" (HuggingFace 上的 AQuA 通常是 test)
        max_samples: 最大加载数量

    Returns:
        AQuASample 列表
    """
    samples = []

    # 尝试 HuggingFace
    if not path:
        try:
            from datasets import load_dataset
            ds = load_dataset("deepmind/aqua_rat", split=split)
            logger.info(f"Loaded AQuA from HF: {len(ds)} samples")
        except Exception as e:
            logger.warning(f"HF load failed ({e}), trying GitHub source...")
            # fallback: 从 GitHub raw JSON 加载
            ds = _load_from_github()
    else:
        import json
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        ds = raw_data if isinstance(raw_data, list) else raw_data.get("data", raw_data)

    for item in ds:
        # 统一字段名
        question = item.get("question", "")
        options = item.get("options", [])
        correct = item.get("correct", "")
        rationale = item.get("rationale", "")

        # AQuA options 可能是 list of str 或单个 str
        if isinstance(options, str):
            options = [opt.strip() for opt in options.split("',") if opt.strip()]

        samples.append(AQuASample(
            question=question,
            options=options,
            correct=correct.strip().upper(),
            rationale=rationale,
            raw=item,
        ))

        if max_samples and len(samples) >= max_samples:
            break

    logger.info(f"Loaded {len(samples)} AQuA samples")
    return samples


def _load_from_github() -> List[Dict[str, Any]]:
    """从 GitHub 原始 JSON 加载 AQuA (离线备用)。"""
    import json
    import urllib.request

    url = "https://raw.githubusercontent.com/deepmind/AQuA/master/test.json"
    with urllib.request.urlopen(url) as resp:
        data = json.loads(resp.read().decode())
    logger.info(f"Loaded AQuA from GitHub: {len(data)} samples")
    return data


def format_prompt(sample: AQuASample, include_rationale: bool = False) -> str:
    """将 AQuA 样本格式化为提示词。

    Args:
        sample: AQuA 样本
        include_rationale: 是否包含人工标注的推理过程 (用于 few-shot 示例)

    Returns:
        格式化的 prompt 字符串
    """
    options_text = "\n".join(sample.options)
    prompt = f"Question: {sample.question}\nOptions:\n{options_text}"

    if include_rationale:
        # Few-shot 示例: 展示完整推理过程 + 干净答案格式
        prompt += (
            f"\n\nLet's think step by step.\n\n"
            f"{sample.rationale}\n\n"
            f"Therefore, the answer is ({sample.correct})."
        )
    else:
        # 评测用 prompt: 明确要求格式
        prompt += (
            f"\n\nLet's think step by step. "
            f"End your final answer with just the letter in parentheses, like (A), (B), (C), (D), or (E)."
        )

    return prompt


def extract_answer(text: str) -> Optional[str]:
    """从模型输出中提取答案选项 (A-E)。

    支持多种格式，包括 LaTeX 包裹:
    - "The answer is E"
    - "Therefore, the answer is (E)"
    - "\\( \\boxed{E} \\)" 或 "$\\boxed{E}$"
    - "E" (单独行)
    - "E)" 或 "(E)"
    """
    import re

    text = text.strip()

    # ---- Step 0: 剥离 LaTeX 包裹 ----
    # \boxed{E} 或 $\boxed{E}$ 或 \( \boxed{E} \)
    m = re.search(r"\\boxed\{([A-E])\}", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # 去掉行内/行间 LaTeX 定界符: \( ... \)  \[ ... \]  $...$  $$...$$
    text = re.sub(r"\\[\(\[]\s*", "", text)
    text = re.sub(r"\\[\)\]]\s*", "", text)
    text = re.sub(r"\$\$?\s*", "", text)
    text = text.strip()

    # 清理残留 LaTeX 命令: \text{...} → 内容
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)

    # ---- Step 1: "answer is X" 模式 ----
    m = re.search(r"(?:answer\s*(?:is|:)?\s*)([A-E])", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()

    # ---- Step 2: 最后一个 (X) 或 X) 或 X.  ----
    m = re.search(r"\(?([A-E])\)?[\.\)]?\s*$", text)
    if m:
        return m.group(1).upper()

    # ---- Step 3: 最后一行是单独的字母 ----
    lines = text.strip().split("\n")
    last = lines[-1].strip().upper()
    if last in "ABCDE" and len(last) == 1:
        return last

    # ---- Step 4: 全文扫描最后一个孤立的 A-E (兜底) ----
    m = re.findall(r"\b([A-E])\b", text)
    if m:
        return m[-1].upper()

    return None
