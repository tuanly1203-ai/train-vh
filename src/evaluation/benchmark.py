"""Stage 5b: Quality Benchmark (WritingBench / Creative Writing)."""

import json
from pathlib import Path
from typing import List, Dict, Any

import torch


WRITING_PROMPTS = [
    "Viết một đoạn mở đầu cho câu chuyện về một người trở lại quê hương sau nhiều năm xa cách.",
    "Miêu tả cảnh hoàng hôn bên bờ sông qua con mắt của một đứa trẻ.",
    "Viết một đoạn đối thoại giữa hai người bạn cũ tình cờ gặp lại nhau.",
    "Kể lại một kỷ niệm tuổi thơ với giọng văn hoài niệm.",
    "Miêu tả một buổi sáng mùa đông ở vùng nông thôn.",
    "Viết về cảm giác cô đơn giữa đám đông thành phố.",
    "Kể về một bữa cơm gia đình ngày giáp Tết.",
    "Miêu tả cơn mưa đầu mùa và những kỷ niệm nó gợi lên.",
    "Viết một đoạn về tình bạn thuở thiếu thời.",
    "Kể lại giây phút chia tay đầy xúc động.",
    "Miêu tả một con đường làng quen thuộc.",
    "Viết về cuộc sống thường nhật ở một thị trấn nhỏ.",
    "Kể về một giấc mơ kỳ lạ và suy nghĩ sau khi tỉnh dậy.",
    "Miêu tả mùi hương gợi nhớ một kỷ niệm xa xưa.",
    "Viết về sự thay đổi của quê hương qua thời gian.",
]


QUALITY_CRITERIA = {
    "coherence": "Mạch lạc: Nội dung có logic, liền mạch, không mâu thuẫn",
    "originality": "Sáng tạo: Không lặp lại khuôn mẫu, có ý tưởng mới",
    "fluency": "Tự nhiên: Câu văn trôi chảy, không gượng gạo",
    "style_adherence": "Phong cách: Giữ đúng giọng văn đặc trưng của tác giả",
}


def build_benchmark_critic_prompt(text: str, criteria: Dict[str, str]) -> str:
    """Build prompt for LLM critic to evaluate writing quality."""
    criteria_text = "\n".join(f"- {k}: {v}" for k, v in criteria.items())
    return f"""Bạn là giám khảo văn học chuyên nghiệp. Đánh giá đoạn văn sau theo các tiêu chí:

{criteria_text}

Cho điểm mỗi tiêu chí từ 1 đến 5. Trả về JSON duy nhất:
{{"coherence": <int>, "originality": <int>, "fluency": <int>, "style_adherence": <int>}}

ĐOẠN VĂN:
{text[:1500]}"""


def evaluate_writing_quality(
    model,
    tokenizer,
    texts: List[str],
) -> List[Dict[str, int]]:
    """Use the model itself as critic to score writing quality (simplified)."""
    scores = []
    for text in texts:
        prompt = build_benchmark_critic_prompt(text, QUALITY_CRITERIA)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100,
                temperature=0.1,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        response = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        import re
        json_match = re.search(r"\{[^}]+\}", response)
        if json_match:
            try:
                score = json.loads(json_match.group())
                scores.append(score)
                continue
            except json.JSONDecodeError:
                pass
        # Default scores if parsing fails
        scores.append({"coherence": 3, "originality": 3, "fluency": 3, "style_adherence": 3})

    return scores


def run_benchmark(
    model,
    tokenizer,
    author_id: str,
    prompts: List[str] = None,
) -> Dict[str, Any]:
    """
    Run writing quality benchmark.

    Generates text from each prompt, then evaluates quality.
    """
    print("=" * 60)
    print("STAGE 5b: Writing Quality Benchmark")
    print("=" * 60)

    if prompts is None:
        prompts = WRITING_PROMPTS

    # Generate outputs
    print(f"\n  Generating {len(prompts)} benchmark outputs...")
    style_prefix = f"<style={author_id}>\n"
    outputs = []
    for prompt in prompts:
        input_text = style_prefix + prompt
        inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            result = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.8,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(
            result[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        outputs.append(generated.strip())

    # Evaluate quality
    print("  Scoring quality...")
    scores = evaluate_writing_quality(model, tokenizer, outputs)

    # Aggregate
    avg_scores = {}
    for criterion in QUALITY_CRITERIA:
        values = [s.get(criterion, 3) for s in scores]
        avg_scores[criterion] = sum(values) / len(values) if values else 0

    report = {
        "prompts_evaluated": len(prompts),
        "average_scores": avg_scores,
        "per_prompt_scores": [
            {"prompt": p[:100], "scores": s, "output_preview": o[:200]}
            for p, s, o in zip(prompts, scores, outputs)
        ],
    }

    # Save
    eval_dir = Path("evaluation")
    eval_dir.mkdir(exist_ok=True)
    with open(eval_dir / "benchmark_scores.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n  Benchmark Results:")
    for k, v in avg_scores.items():
        print(f"    {k}: {v:.2f} / 5.0")

    return report
