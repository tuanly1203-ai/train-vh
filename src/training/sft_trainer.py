"""Stage 3: SFT Training with LoRA — Style Imprinting."""

import json
from pathlib import Path
from typing import Dict, Any, Optional

import torch
from datasets import Dataset, concatenate_datasets


def load_training_dataset(data_dir: str) -> Dataset:
    """Load chunks.jsonl as a HuggingFace Dataset."""
    chunks_file = Path(data_dir) / "chunks.jsonl"
    records = []
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            records.append({"text": record["text"]})
    return Dataset.from_list(records)


def load_general_data(ratio: float, corpus_size: int) -> Optional[Dataset]:
    """
    Load a small portion of general instruction data to prevent catastrophic forgetting.
    Uses OpenHermes or similar if available, otherwise returns None.
    """
    try:
        from datasets import load_dataset

        n_general = max(int(corpus_size * ratio), 50)
        print(f"  Loading {n_general} general instruction examples...")
        ds = load_dataset(
            "teknium/OpenHermes-2.5",
            split=f"train[:{n_general}]",
            trust_remote_code=True,
        )
        # Convert to plain text format
        records = []
        for row in ds:
            if "conversations" in row:
                convs = row["conversations"]
                text_parts = []
                for c in convs:
                    if c.get("from") == "human":
                        text_parts.append(f"User: {c['value']}")
                    elif c.get("from") == "gpt":
                        text_parts.append(f"Assistant: {c['value']}")
                if text_parts:
                    records.append({"text": "\n".join(text_parts)})
        if records:
            print(f"  Loaded {len(records)} general examples for anti-forgetting mix.")
            return Dataset.from_list(records)
    except Exception as e:
        print(f"  WARNING: Could not load general data: {e}")
        print(f"  Continuing without general data mix.")
    return None


def add_style_token_to_tokenizer(tokenizer, author_id: str):
    """Add the style special token to the tokenizer vocabulary."""
    style_token = f"<style={author_id}>"
    special_tokens = {"additional_special_tokens": [style_token]}
    num_added = tokenizer.add_special_tokens(special_tokens)
    print(f"  Added {num_added} special token(s): {style_token}")
    return tokenizer


def run_sft_training(
    data_dir: str,
    author_id: str,
    base_model: str = "Qwen/Qwen3.5-32B-Instruct",
    quantization: str = "8bit",
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
    lr_scheduler: str = "cosine",
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    lora_rank: int = 128,
    lora_alpha: int = 256,
    lora_dropout: float = 0.05,
    max_seq_length: int = 1024,
    general_data_ratio: float = 0.05,
    output_dir: str = "./checkpoints/sft",
) -> Dict[str, Any]:
    """
    Full Stage 3: SFT Training with LoRA.

    Trains the model on author corpus with style token prefix,
    using next-token prediction (not instruction format).
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig

    print("=" * 60)
    print("STAGE 3: SFT Training — Style Imprinting")
    print("=" * 60)

    # Load dataset
    print("\n[1/5] Loading training data...")
    dataset = load_training_dataset(data_dir)
    corpus_size = len(dataset)
    print(f"  Corpus: {corpus_size} chunks")

    # Mix in general data
    general_ds = load_general_data(general_data_ratio, corpus_size)
    if general_ds is not None:
        dataset = concatenate_datasets([dataset, general_ds]).shuffle(seed=42)
        print(f"  Mixed dataset: {len(dataset)} total examples")

    # Load tokenizer
    print("\n[2/5] Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Add style token
    tokenizer = add_style_token_to_tokenizer(tokenizer, author_id)

    # Quantization config
    bnb_config = None
    if quantization == "8bit":
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    elif quantization == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    # Resize embeddings for new style token
    model.resize_token_embeddings(len(tokenizer))

    # Prepare for k-bit training
    if bnb_config is not None:
        model = prepare_model_for_kbit_training(model)

    # LoRA config
    print("\n[3/5] Applying LoRA...")
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Training config
    print("\n[4/5] Configuring trainer...")
    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type=lr_scheduler,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        fp16=False,
        bf16=True,
        logging_steps=25,
        save_steps=200,
        save_total_limit=3,
        dataloader_num_workers=4,
        report_to="none",
        max_seq_length=max_seq_length,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )

    # Train
    print("\n[5/5] Training...")
    train_result = trainer.train()

    # Save
    print("\n  Saving model adapter...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training log
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    log_history = trainer.state.log_history
    with open(logs_dir / "sft_training_log.jsonl", "w") as f:
        for entry in log_history:
            f.write(json.dumps(entry) + "\n")

    metrics = {
        "train_loss": train_result.training_loss,
        "train_runtime": train_result.metrics.get("train_runtime", 0),
        "train_samples": len(dataset),
        "epochs": epochs,
    }
    print(f"\n  SFT Training complete. Loss: {metrics['train_loss']:.4f}")
    return metrics
