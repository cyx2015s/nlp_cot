"""主入口 — 思维链推理评测。

Usage:
    # 基础 CoT
    python main.py --config configs/default.yaml

    # Self-Consistency
    python main.py --config configs/default.yaml --strategy self_consistency

    # Multi-Agent Debate
    python main.py --config configs/default.yaml --strategy multi_agent
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path

from cot_reasoning.config import AppConfig
from cot_reasoning.data.aqua import load_aqua
from cot_reasoning.llm.client import LLMClient
from cot_reasoning.strategies import create_strategy
from cot_reasoning.evaluation.metrics import compute_accuracy, print_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cot-reasoning")


def main():
    parser = argparse.ArgumentParser(description="思维链推理评测")
    parser.add_argument("--config", "-c", type=str, default="configs/default.yaml")
    parser.add_argument("--strategy", "-s", type=str, default=None,
                        help="覆盖策略: cot, self_consistency, rag_cot, multi_agent")
    parser.add_argument("--max-samples", "-n", type=int, default=None,
                        help="覆盖最大样本数")
    args = parser.parse_args()

    # ---- 加载配置 ----
    config_path = args.config
    if not Path(config_path).exists():
        config_path = str(Path(__file__).parent / config_path)

    try:
        config = AppConfig.from_yaml(config_path)
        logger.info(f"Loaded config from {config_path}")
    except FileNotFoundError:
        logger.warning(f"Config not found: {config_path}. Using defaults.")
        config = AppConfig()

    config.resolve_api_key()

    # 命令行覆盖
    if args.strategy:
        config.strategy.name = args.strategy
    if args.max_samples is not None:
        config.data.max_samples = args.max_samples

    random.seed(config.seed)

    logger.info("=" * 60)
    logger.info(f"Strategy: {config.strategy.name}")
    logger.info(f"Model: {config.llm.model} @ {config.llm.api_base}")
    logger.info(f"Few-shot examples: {config.strategy.few_shot_examples}")
    logger.info(f"Max samples: {config.data.max_samples}")
    logger.info("=" * 60)

    # ---- 加载数据 ----
    logger.info("Loading AQuA dataset...")
    samples = load_aqua(
        path=config.data.dataset_path,
        split=config.data.split,
        max_samples=config.data.max_samples,
    )
    logger.info(f"Loaded {len(samples)} samples")

    # ---- 构建 few-shot 示例 (用前 k 个样本作为示例，不参与评测) ----
    few_shot_pool = []
    eval_start = 0
    if config.strategy.few_shot_examples > 0 and config.strategy.few_shot_examples < len(samples):
        eval_start = config.strategy.few_shot_examples
        few_shot_pool = samples[:eval_start]
        logger.info(f"Using {len(few_shot_pool)} samples as few-shot examples")

    eval_samples = samples[eval_start:]
    
    # ---- 创建 LLM 客户端 ----
    client = LLMClient(
        api_key=config.llm.api_key,
        api_base=config.llm.api_base,
        model=config.llm.model,
        max_tokens=config.llm.max_tokens,
        temperature=config.llm.temperature,
        top_p=config.llm.top_p,
        timeout=config.llm.timeout,
    )

    # ---- 创建策略 ----
    strategy_kwargs = {"client": client, "few_shot_examples": few_shot_pool}
    if config.strategy.name == "self_consistency":
        strategy_kwargs["num_paths"] = config.strategy.num_paths
    elif config.strategy.name == "rag_cot":
        # RAG: 整个样本池作为检索源（few_shot_pool 是固定示例，额外传入检索池）
        strategy_kwargs["top_k"] = config.strategy.top_k
        # 检索池 = 全量加载的数据中，排除当前评测样本的部分
        # 这里传入全部 samples；reason() 时会自动排除当前 query
        strategy_kwargs["retrieval_pool"] = samples            # 大盘检索池
        strategy_kwargs["max_few_shot"] = config.strategy.few_shot_examples
    elif config.strategy.name == "multi_agent":
        strategy_kwargs["num_agents"] = config.strategy.num_agents
        strategy_kwargs["debate_rounds"] = config.strategy.debate_rounds

    strategy = create_strategy(config.strategy.name, **strategy_kwargs)

    # ---- 推理 ----
    logger.info(f"Running inference on {len(eval_samples)} samples...")
    from tqdm import tqdm

    predictions = []
    references = []

    for sample in tqdm(eval_samples, desc="Reasoning"):
        pred = strategy.reason(sample)
        predictions.append(pred)
        references.append(sample.correct)

    # ---- 评估 ----
    metrics = compute_accuracy(predictions, references)
    print_report(metrics, config.strategy.name)

    # ---- 保存结果 ----
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    result_path = Path(config.output_dir) / f"results_{config.strategy.name}.txt"
    detail_path = Path(config.output_dir) / f"results_{config.strategy.name}_detail.txt"

    with open(result_path, "w", encoding="utf-8") as f:
        f.write(f"Strategy: {config.strategy.name}\n")
        f.write(f"Model: {config.llm.model}\n")
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Correct: {metrics['correct']}/{metrics['total']}\n")
        f.write(f"Unknown: {metrics['unknown']}\n\n")
        f.write("Per-sample results:\n")
        for i, (pred, ref) in enumerate(zip(predictions, references)):
            correct = pred.upper() == ref.upper()
            f.write(f"{i}: pred={pred} ref={ref} {'✓' if correct else '✗'}\n")

    # 详细文件：包含题目、选项、正确答案、模型预测
    with open(detail_path, "w", encoding="utf-8") as f:
        f.write(f"Strategy: {config.strategy.name}\n")
        f.write(f"Model: {config.llm.model}\n")
        f.write(f"Accuracy: {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['total']})\n")
        f.write("=" * 60 + "\n\n")
        for i, sample in enumerate(eval_samples):
            pred = predictions[i]
            ref = references[i]
            correct = pred.upper() == ref.upper()
            f.write(f"[Sample {i}] {'✓' if correct else '✗'}\n")
            f.write(f"Question: {sample.question}\n")
            for opt in sample.options:
                f.write(f"  {opt}\n")
            f.write(f"Correct: {ref}    Predicted: {pred}\n")
            if sample.rationale:
                f.write(f"Rationale: {sample.rationale[:200]}...\n")
            f.write("-" * 60 + "\n\n")

    logger.info(f"Summary saved to {result_path}")
    logger.info(f"Details (with questions) saved to {detail_path}")


if __name__ == "__main__":
    main()
