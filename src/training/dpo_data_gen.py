"""Stage 4 - Step 1: Automatically generate DPO preference pairs."""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

import torch
from tqdm import tqdm


def extract_prompts_from_corpus(data_dir: str, n_prompts: int = 200) -> List[str]:
    """
    Extract diverse prompts from the corpus:
    1. Opening sentences (truncated) as continuation prompts.
    2. Named entities and concepts as topic prompts.
    """
    raw_file = Path(data_dir) / "chunks_raw.jsonl"
    chunks = []
    with open(raw_file, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line)["raw_text"])

    prompts = []

    # Strategy 1: Take first 1-2 sentences of random chunks as prompts
    for chunk in chunks:
        sentences = re.split(r"(?<=[.!?…])\s+", chunk.strip())
        if sentences and len(sentences[0]) > 20:
            # Take first sentence as prompt, model should continue
            prompt = sentences[0]
            if len(prompt) > 300:
                prompt = prompt[:300]
            prompts.append(prompt)

        if len(prompts) >= n_prompts * 2:
            break

    # Deduplicate and limit
    seen = set()
    unique_prompts = []
    for p in prompts:
        key = p[:50]
        if key not in seen:
            seen.add(key)
            unique_prompts.append(p)

    # Shuffle and limit
    import random
    random.seed(42)
    random.shuffle(unique_prompts)
    return unique_prompts[:n_prompts]


def generate_candidates(
    prompt: str,
    model_sft,
    tokenizer,
    model_base=None,
    tokenizer_base=None,
    author_id: str = "",
    max_new_tokens: int = 256,
) -> Dict[str, str]:
    """
    Generate 3 candidates for a prompt:
    - A: SFT model, high temperature (creative)
    - B: SFT model, low temperature (safe)
    - C: Base model, medium temperature (no style)
    """
    style_prefix = f"<style={author_id}>\n" if author_id else ""

    def _generate(model, tok, temp, prefix=""):
        input_text = prefix + prompt
        inputs = tok(input_text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        generated = tok.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return generated.strip()

    candidate_a = _generate(model_sft, tokenizer, temp=0.9, prefix=style_prefix)
    candidate_b = _generate(model_sft, tokenizer, temp=0.4, prefix=style_prefix)

    if model_base is not None and tokenizer_base is not None:
        candidate_c = _generate(model_base, tokenizer_base, temp=0.7)
    else:
        # Use SFT model without style prefix as proxy for base
        candidate_c = _generate(model_sft, tokenizer, temp=0.7, prefix="")

    return {"A": candidate_a, "B": candidate_b, "C": candidate_c}


def build_critic_prompt(
    candidates: Dict[str, str],
    exemplars: List[str],
) -> str:
    """Build the LLM critic prompt for scoring candidates."""
    exemplar_text = "\n---\n".join(exemplars[:3])
    return f"""Bạn là chuyên gia phân tích phong cách văn học.

CORPUS MẪU CỦA TÁC GIẢ:
{exemplar_text}

ĐÁNH GIÁ ĐỘ TƯƠNG ĐỒNG PHONG CÁCH với các tiêu chí:
1. Từ vựng đặc trưng (0–3): có dùng từ/cụm từ đặc trưng của tác giả không?
2. Nhịp câu (0–3): cấu trúc câu ngắn/dài, có ngắt nhịp đặc trưng không?
3. Giọng kể (0–2): ngôi kể, khoảng cách với sự kiện, tone cảm xúc
4. Logic lập luận (0–2): cách triển khai ý, có "signature move" không?

Trả về JSON duy nhất (không giải thích thêm):
{{"score_A": <int 0-10>, "score_B": <int 0-10>, "score_C": <int 0-10>, "reasoning": "<1 dòng>"}}

CÁC BẢN ĐÁNH GIÁ:
A: {candidates['A'][:800]}
B: {candidates['B'][:800]}
C: {candidates['C'][:800]}"""


def parse_critic_response(response: str) -> Dict[str, Any]:
    """Parse JSON scores from critic LLM response."""
    # Try to find JSON in response
    json_match = re.search(r"\{[^}]+\}", response)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    return None


def score_candidates_with_critic(
    critic_model,
    critic_tokenizer,
    candidates: Dict[str, str],
    exemplars: List[str],
) -> Dict[str, Any]:
    """Use critic LLM to score the candidates."""
    prompt = build_critic_prompt(candidates, exemplars)
    inputs = critic_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(critic_model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = critic_model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.1,
            do_sample=False,
            pad_token_id=critic_tokenizer.pad_token_id or critic_tokenizer.eos_token_id,
        )
    response = critic_tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return parse_critic_response(response)


def create_dpo_pairs(
    scored_data: List[Dict[str, Any]],
    score_gap_threshold: int = 2,
) -> List[Dict[str, str]]:
    """
    Create DPO pairs from scored candidates.
    chosen = highest scoring, rejected = lowest scoring.
    Only keep pairs with sufficient score gap.
    """
    pairs = []
    for item in scored_data:
        scores = item.get("scores")
        if scores is None:
            continue

        candidates = item["candidates"]
        prompt = item["prompt"]

        score_map = {
            "A": scores.get("score_A", 0),
            "B": scores.get("score_B", 0),
            "C": scores.get("score_C", 0),
        }

        sorted_keys = sorted(score_map.keys(), key=lambda k: score_map[k], reverse=True)
        best_key = sorted_keys[0]
        worst_key = sorted_keys[-1]

        gap = score_map[best_key] - score_map[worst_key]
        if gap >= score_gap_threshold:
            pairs.append({
                "prompt": prompt,
                "chosen": candidates[best_key],
                "rejected": candidates[worst_key],
                "score_chosen": score_map[best_key],
                "score_rejected": score_map[worst_key],
            })

    print(f"  Created {len(pairs)} DPO pairs (threshold gap >= {score_gap_threshold})")
    return pairs


def run_dpo_data_generation(
    data_dir: str,
    author_id: str,
    sft_model_path: str,
    base_model: str = "Qwen/Qwen3.5-32B-Instruct",
    embedding_model: str = "BAAI/bge-m3",
    n_prompts: int = 200,
    score_gap_threshold: int = 2,
) -> str:
    """
    Full auto DPO data generation pipeline:
    1. Extract prompts from corpus
    2. Generate candidates with SFT model
    3. Score with critic LLM
    4. Create DPO pairs
    5. Save to dpo_pairs.jsonl
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from ..style.rag import StyleRAG

    print("=" * 60)
    print("STAGE 4a: Auto DPO Data Generation")
    print("=" * 60)

    # Extract prompts
    print("\n[1/5] Extracting prompts from corpus...")
    prompts = extract_prompts_from_corpus(data_dir, n_prompts=n_prompts)
    print(f"  Extracted {len(prompts)} prompts")

    # Load SFT model
    print("\n[2/5] Loading SFT model...")
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model_sft = PeftModel.from_pretrained(base, sft_model_path)
    model_sft.eval()

    # Load RAG for exemplars
    print("\n[3/5] Loading style RAG...")
    rag = StyleRAG(data_dir, embedding_model=embedding_model)

    # Generate and score
    print("\n[4/5] Generating and scoring candidates...")
    scored_data = []
    for prompt in tqdm(prompts, desc="Generating DPO pairs"):
        try:
            candidates = generate_candidates(
                prompt, model_sft, tokenizer, author_id=author_id
            )
            exemplars = rag.retrieve(prompt, top_k=3)
            scores = score_candidates_with_critic(
                base, tokenizer, candidates, exemplars
            )
            scored_data.append({
                "prompt": prompt,
                "candidates": candidates,
                "scores": scores,
            })
        except Exception as e:
            print(f"  WARNING: Failed for prompt '{prompt[:50]}...': {e}")

    # Create pairs
    print("\n[5/5] Creating DPO pairs...")
    pairs = create_dpo_pairs(scored_data, score_gap_threshold=score_gap_threshold)

    # Save
    output_file = Path(data_dir) / "dpo_pairs.jsonl"
    with open(output_file, "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    # Save critic scores log
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    with open(logs_dir / "orpo_critic_scores.jsonl", "w", encoding="utf-8") as f:
        for item in scored_data:
            log_entry = {
                "prompt": item["prompt"][:100],
                "scores": item["scores"],
            }
            f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

    print(f"\n  Saved {len(pairs)} DPO pairs to {output_file}")
    return str(output_file)
