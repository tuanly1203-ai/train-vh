#!/usr/bin/env python3
"""
AI Author Style Training Pipeline — Main Runner.

Orchestrates all 5 stages from raw corpus to evaluated model.

Usage:
    python run_pipeline.py --config config/author_config.yaml
    python run_pipeline.py --config config/author_config.yaml --stage 3  # Start from stage 3
    python run_pipeline.py --config config/author_config.yaml --stage 1 --end-stage 2  # Run stages 1-2 only
"""

import argparse
import json
import sys
import time
from pathlib import Path

import yaml


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_stage_1(config: dict) -> dict:
    """Stage 1: Data Ingestion & Preprocessing."""
    from src.data.ingestion import ingest_raw_corpus
    from src.data.chunker import create_styled_chunks, save_chunks

    print("\n" + "=" * 60)
    print("STAGE 1: Data Ingestion & Preprocessing")
    print("=" * 60)

    author_cfg = config["author"]
    data_cfg = config["data"]

    # Step 1: Convert raw files to text
    print("\n[Step 1] Converting raw files to plain text...")
    corpus = ingest_raw_corpus(data_cfg["raw_dir"])

    if not corpus:
        print("ERROR: No files successfully ingested. Aborting.")
        sys.exit(1)

    # Steps 2-4: Chunk, filter, style tag
    print("\n[Step 2-4] Chunking, filtering, and tagging...")
    chunks = create_styled_chunks(
        corpus,
        author_id=author_cfg["id"],
        chunk_size_tokens=data_cfg["chunk_size_tokens"],
        chunk_max_tokens=data_cfg.get("chunk_max_tokens", 768),
        chunk_overlap=data_cfg["chunk_overlap"],
        min_tokens=data_cfg.get("min_token_filter", 50),
        max_tokens_no_punct=data_cfg.get("max_token_no_punct", 1200),
        special_char_threshold=data_cfg.get("special_char_density_threshold", 0.20),
    )

    # Save
    stats = save_chunks(chunks, "data")

    # Check minimum chunks
    min_required = data_cfg["min_chunks_required"]
    if stats["total_chunks"] < min_required:
        print(f"\n  WARNING: Only {stats['total_chunks']} chunks (< {min_required} required).")
        print("  Pipeline will continue with smaller batch config.")
        # Adjust training batch size dynamically
        if stats["total_chunks"] < 100:
            config["training"]["sft"]["batch_size"] = 1
            config["training"]["sft"]["grad_accum"] = 4

    return stats


def run_stage_2(config: dict) -> dict:
    """Stage 2: Style Profiling & Vector Indexing."""
    from src.style.embedder import run_style_profiling

    print("\n" + "=" * 60)
    print("STAGE 2: Style Profiling & Vector Indexing")
    print("=" * 60)

    model_cfg = config["model"]
    results = run_style_profiling(
        data_dir="data",
        embedding_model=model_cfg["embedding_model"],
    )
    return results


def run_stage_3(config: dict) -> dict:
    """Stage 3: SFT Training."""
    from src.training.sft_trainer import run_sft_training

    author_cfg = config["author"]
    model_cfg = config["model"]
    sft_cfg = config["training"]["sft"]

    results = run_sft_training(
        data_dir="data",
        author_id=author_cfg["id"],
        base_model=model_cfg["base_model"],
        quantization=model_cfg["quantization"],
        epochs=sft_cfg["epochs"],
        batch_size=sft_cfg["batch_size"],
        grad_accum=sft_cfg["grad_accum"],
        lr=sft_cfg["lr"],
        lr_scheduler=sft_cfg.get("lr_scheduler", "cosine"),
        warmup_ratio=sft_cfg.get("warmup_ratio", 0.1),
        weight_decay=sft_cfg.get("weight_decay", 0.01),
        lora_rank=sft_cfg["lora_rank"],
        lora_alpha=sft_cfg["lora_alpha"],
        lora_dropout=sft_cfg.get("lora_dropout", 0.05),
        max_seq_length=sft_cfg.get("max_seq_length", 1024),
        general_data_ratio=sft_cfg.get("general_data_ratio", 0.05),
        output_dir="./checkpoints/sft",
    )
    return results


def run_stage_4(config: dict) -> dict:
    """Stage 4: Auto DPO Data Generation + ORPO Training."""
    from src.training.dpo_data_gen import run_dpo_data_generation
    from src.training.orpo_trainer import run_orpo_training

    author_cfg = config["author"]
    model_cfg = config["model"]
    orpo_cfg = config["training"]["orpo"]

    # Step 1: Generate preference pairs
    print("\n--- Stage 4a: Auto DPO Data Generation ---")
    run_dpo_data_generation(
        data_dir="data",
        author_id=author_cfg["id"],
        sft_model_path="./checkpoints/sft",
        base_model=model_cfg["base_model"],
        embedding_model=model_cfg["embedding_model"],
        n_prompts=orpo_cfg.get("n_prompts", 200),
        score_gap_threshold=orpo_cfg.get("score_gap_threshold", 2),
    )

    # Step 2: ORPO Training
    print("\n--- Stage 4b: ORPO Training ---")
    results = run_orpo_training(
        data_dir="data",
        sft_model_path="./checkpoints/sft",
        base_model=model_cfg["base_model"],
        epochs=orpo_cfg["epochs"],
        batch_size=orpo_cfg["batch_size"],
        grad_accum=orpo_cfg["grad_accum"],
        lr=orpo_cfg["lr"],
        beta=orpo_cfg["beta"],
        max_length=orpo_cfg.get("max_length", 1024),
        max_prompt_length=orpo_cfg.get("max_prompt_length", 512),
        output_dir="./checkpoints/orpo",
    )
    return results


def run_stage_5(config: dict) -> dict:
    """Stage 5: Evaluation & Benchmark."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from src.evaluation.fidelity import run_fidelity_evaluation
    from src.evaluation.benchmark import run_benchmark

    author_cfg = config["author"]
    model_cfg = config["model"]
    eval_cfg = config["evaluation"]

    # Load the final (ORPO) model
    print("\n  Loading final model for evaluation...")
    orpo_path = "./checkpoints/orpo"
    sft_path = "./checkpoints/sft"

    # Determine which checkpoint to evaluate
    model_path = orpo_path if Path(orpo_path).exists() else sft_path

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_cfg["base_model"],
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    base.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(base, model_path)
    model.eval()

    # Run fidelity evaluation
    fidelity = run_fidelity_evaluation(
        model=model,
        tokenizer=tokenizer,
        data_dir="data",
        author_id=author_cfg["id"],
        embedding_model=model_cfg["embedding_model"],
        n_samples=eval_cfg["n_eval_samples"],
        cosine_target=eval_cfg["cosine_sim_target"],
        attribution_target=eval_cfg["attribution_accuracy_target"],
        lexical_target=eval_cfg["lexical_overlap_target"],
        ngram_threshold=eval_cfg.get("verbatim_ngram_threshold", 10),
        verbatim_max=eval_cfg.get("verbatim_overlap_max", 0.05),
    )

    # Run benchmark
    benchmark = run_benchmark(
        model=model,
        tokenizer=tokenizer,
        author_id=author_cfg["id"],
    )

    return {"fidelity": fidelity, "benchmark": benchmark}


def main():
    parser = argparse.ArgumentParser(
        description="AI Author Style Training Pipeline"
    )
    parser.add_argument(
        "--config", required=True, help="Path to author config YAML"
    )
    parser.add_argument(
        "--stage", type=int, default=1,
        help="Start from this stage (1-5, default: 1)"
    )
    parser.add_argument(
        "--end-stage", type=int, default=5,
        help="End at this stage (1-5, default: 5)"
    )
    args = parser.parse_args()

    config = load_config(args.config)

    print("=" * 60)
    print("AI Author Style Training Pipeline")
    print("=" * 60)
    print(f"  Author: {config['author']['display_name']} ({config['author']['id']})")
    print(f"  Base Model: {config['model']['base_model']}")
    print(f"  Stages: {args.stage} → {args.end_stage}")
    print("=" * 60)

    stages = {
        1: ("Data Ingestion & Preprocessing", run_stage_1),
        2: ("Style Profiling & Vector Indexing", run_stage_2),
        3: ("SFT Training", run_stage_3),
        4: ("Auto DPO/ORPO", run_stage_4),
        5: ("Evaluation & Benchmark", run_stage_5),
    }

    results = {}
    total_start = time.time()

    for stage_num in range(args.stage, args.end_stage + 1):
        name, func = stages[stage_num]
        print(f"\n{'#' * 60}")
        print(f"# Starting Stage {stage_num}: {name}")
        print(f"{'#' * 60}")

        stage_start = time.time()
        try:
            result = func(config)
            elapsed = time.time() - stage_start
            results[f"stage_{stage_num}"] = {
                "status": "success",
                "elapsed_seconds": elapsed,
                "result": result,
            }
            print(f"\n  Stage {stage_num} completed in {elapsed:.1f}s")
        except Exception as e:
            elapsed = time.time() - stage_start
            results[f"stage_{stage_num}"] = {
                "status": "failed",
                "elapsed_seconds": elapsed,
                "error": str(e),
            }
            print(f"\n  Stage {stage_num} FAILED after {elapsed:.1f}s: {e}")
            import traceback
            traceback.print_exc()
            print("\n  Pipeline aborted.")
            break

    total_elapsed = time.time() - total_start

    # Save pipeline report
    report = {
        "config": {
            "author": config["author"],
            "model": config["model"]["base_model"],
        },
        "total_elapsed_seconds": total_elapsed,
        "stages": results,
    }

    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    with open(logs_dir / "pipeline_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print(f"Total time: {total_elapsed:.1f}s ({total_elapsed/3600:.1f}h)")
    print("=" * 60)

    # Summary
    for stage_key, stage_data in results.items():
        status = stage_data["status"].upper()
        elapsed = stage_data["elapsed_seconds"]
        print(f"  {stage_key}: {status} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
