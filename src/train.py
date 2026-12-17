"""Optional local Hugging Face/LoRA training with explicit hardware guards."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("train")


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def check_hardware() -> tuple[bool, str]:
    try:
        import torch
    except ImportError:
        return False, "PyTorch is not installed"
    if not torch.cuda.is_available():
        return False, "No CUDA GPU detected; this 46.7B model should not be trained locally"
    total_gb = sum(torch.cuda.mem_get_info(index)[1] for index in range(torch.cuda.device_count())) / (1024**3)
    if total_gb < 24:
        return False, f"Insufficient aggregate GPU memory: {total_gb:.1f} GB available, at least 24 GB required"
    return True, f"CUDA available with {total_gb:.1f} GB aggregate memory"


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional local SAPAssist LoRA training")
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument("--allow-local-training", action="store_true")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    if not args.allow_local_training or not config["training"]["enabled"]:
        raise SystemExit(
            "Local training was not launched. Enable it explicitly only in the Adaption/hosted environment "
            "or pass --allow-local-training after setting training.enabled=true."
        )
    hardware_ok, hardware_message = check_hardware()
    if not hardware_ok:
        raise SystemExit(hardware_message)

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(f"Missing local training dependency: {exc}") from exc

    training = config["training"]
    model_id = config["model"]["base_model_id"]
    dataset = load_dataset("json", data_files={
        "train": config["dataset"]["train_file"],
        "validation": config["dataset"]["validation_file"],
    })
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=quantization, device_map="auto", torch_dtype=torch.bfloat16
    )
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=training["lora_rank"],
        lora_alpha=training["lora_alpha"],
        lora_dropout=training["lora_dropout"],
        target_modules=training["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)

    max_length = training["max_sequence_length"]

    def tokenize(example: dict) -> dict:
        output = example["output"]
        if isinstance(output, str):
            output_text = output
        else:
            output_text = json.dumps(output, ensure_ascii=False)
        text = f"{example['instruction']}\n{example['input']}\n{output_text}"
        encoded = tokenizer(text, truncation=True, max_length=max_length)
        encoded["labels"] = encoded["input_ids"].copy()
        return encoded

    tokenized = dataset.map(tokenize)
    output_dir = Path(config["output_dir"])
    arguments = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=training["epochs"],
        learning_rate=training["learning_rate"],
        per_device_train_batch_size=training["batch_size"],
        gradient_accumulation_steps=training["gradient_accumulation_steps"],
        warmup_ratio=training["warmup_ratio"],
        lr_scheduler_type=training["scheduler"],
        optim=training["optimizer"],
        max_grad_norm=training["gradient_clipping"],
        per_device_eval_batch_size=training["batch_size"],
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to=[],
        seed=config["seed"],
    )
    trainer = Trainer(model=model, args=arguments, train_dataset=tokenized["train"],
                      eval_dataset=tokenized["validation"], processing_class=tokenizer)
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Local LoRA checkpoint saved to %s", output_dir)


if __name__ == "__main__":
    main()
