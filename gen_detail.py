"""用法: python gen_detail.py"""
from cot_reasoning.data.aqua import load_aqua
from pathlib import Path

STRATEGIES = ["cot", "self_consistency"]

for strategy in STRATEGIES:
    result_file = Path(f"output/results_{strategy}.txt")
    if not result_file.exists():
        print(f"Skip: {result_file} not found")
        continue

    # 加载数据（与跑实验时相同参数）
    samples = load_aqua(max_samples=50)
    few_shot = 3
    eval_samples = samples[few_shot:]

    # 从已有结果文件解析预测
    predictions = []
    lines = result_file.read_text(encoding="utf-8").split("\n")
    for line in lines:
        if "pred=" in line and "ref=" in line:
            # "0: pred=B ref=B ✓"
            try:
                pred = line.split("pred=")[1].split(" ")[0]
                predictions.append(pred)
            except IndexError:
                pass

    detail_path = Path(f"output/results_{strategy}_detail.txt")
    correct_count = sum(
        1 for p, s in zip(predictions, eval_samples)
        if p.upper() == s.correct.upper()
    )

    with open(detail_path, "w", encoding="utf-8") as f:
        f.write(f"Strategy: {strategy}\n")
        f.write(f"Model: deepseek-chat\n")
        f.write(f"Accuracy: {correct_count}/{len(eval_samples)} ({correct_count/len(eval_samples):.4f})\n")
        f.write("=" * 60 + "\n\n")

        for i, sample in enumerate(eval_samples):
            pred = predictions[i] if i < len(predictions) else "?"
            ref = sample.correct
            ok = pred.upper() == ref.upper()
            mark = "✓" if ok else "✗"

            f.write(f"[Sample {i}] {mark}\n")
            f.write(f"Question: {sample.question}\n")
            for opt in sample.options:
                f.write(f"  {opt}\n")
            f.write(f"Correct: {ref}    Predicted: {pred}\n")
            if sample.rationale:
                f.write(f"Rationale: {sample.rationale[:300]}...\n")
            f.write("-" * 60 + "\n\n")

    print(f"{strategy}: {detail_path} ({correct_count}/{len(eval_samples)})")
