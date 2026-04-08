"""Stage 4 - Step 2: ORPO Training for style preference alignment."""

import json
from pathlib import Path
from typing import Dict, Any

import torch
from datasets import Dataset


def load_dpo_dataset(data_dir: str) -> Dataset:
    """Load DPO pairs from JSONL as HuggingFace Dataset."""
    pairs_file = Path(data_dir) / "dpo_pairs.jsonl"
    records = []
    with open(pairs_file, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            records.append({
                "prompt": record["prompt"],
                "chosen": record["chosen"],
                "rejected": record["rejected"],
            })
    return Dataset.from_list(records)


def run_orpo_training(
    data_dir: str,
    sft_model_path: str,
    base_model: str = "Qwen/Qwen3.5-32B-Instruct",
    epochs: int = 1,
    batch_size: int = 1,
    grad_accum: int = 16,
    lr: float = 5e-5,
    beta: float = 0.1,
    max_length: int = 1024,
    max_prompt_length: int = 512,
    output_dir: str = "./checkpoints/orpo",
) -> Dict[str, Any]:
    """
    Full Stage 4b: ORPO Training.

    Uses preference pairs (chosen/rejected) to teach the model
    to distinguish on-style vs off-style outputs.
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel, LoraConfig
    from trl import ORPOTrainer, ORPOConfig

    print("=" * 60)
    print("STAGE 4b: ORPO Training — Style Preference")
    print("=" * 60)

    # Load preference dataset
    print("\n[1/4] Loading preference dataset...")
    dataset = load_dpo_dataset(data_dir)
    print(f"  Loaded {len(dataset)} preference pairs")

    if len(dataset) < 10:
        print("  WARNING: Very few preference pairs. ORPO may not converge well.")
        print("  Consider lowering score_gap_threshold or generating more prompts.")

    # Load SFT model (the one we'll continue training)
    print("\n[2/4] Loading SFT model for ORPO...")
    tokenizer = AutoTokenizer.from_pretrained(sft_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(model, sft_model_path)
    model = model.merge_and_unload()  # Merge SFT LoRA before applying new LoRA

    # Apply fresh LoRA for ORPO
    print("\n[3/4] Configuring ORPO trainer...")
    orpo_lora = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    orpo_config = ORPOConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        beta=beta,
        bf16=True,
        max_length=max_length,
        max_prompt_length=max_prompt_length,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = ORPOTrainer(
        model=model,
        args=orpo_config,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=orpo_lora,
    )

    # Train
    print("\n[4/4] Training ORPO...")
    train_result = trainer.train()

    # Save
    print("\n  Saving ORPO model adapter...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training log
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    log_history = trainer.state.log_history
    with open(logs_dir / "orpo_training_log.jsonl", "w") as f:
        for entry in log_history:
            f.write(json.dumps(entry) + "\n")

    metrics = {
        "train_loss": train_result.training_loss,
        "train_runtime": train_result.metrics.get("train_runtime", 0),
        "train_samples": len(dataset),
        "epochs": epochs,
    }
    print(f"\n  ORPO Training complete. Loss: {metrics['train_loss']:.4f}")
    return metrics
