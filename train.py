import os
import json
from pathlib import Path
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, PeftModel
from huggingface_hub import login

# Constants
MODEL_NAME = "Qwen/Qwen3-8B"
JSONL_PATH = "/workspace/mcd_rag_qa_ko_stt_typos_10000.jsonl"
OUTPUT_DIR = "/workspace/output"
EPOCHS = 2
BATCH_SIZE = 4
LEARNING_RATE = 5e-4
MAX_SEQ_LENGTH = 256
HF_TOKEN_ENV_VAR = "HF_TOKEN"
TARGET_REPO = "atm77777/qwen10000-8b"

def log_warning(message: str) -> None:
    print(f"[WARN] {message}")

def get_hf_token() -> str:
    token = os.environ.get(HF_TOKEN_ENV_VAR, "").strip()
    if not token:
        raise EnvironmentError(
            f"Environment variable '{HF_TOKEN_ENV_VAR}' is required to access Hugging Face resources."
        )
    return token

def safe_hf_login(token_env_var: str = "HF_TOKEN") -> None:
    token = os.environ.get(token_env_var, "").strip()
    if not token:
        raise EnvironmentError(
            f"Environment variable '{token_env_var}' is required for Hugging Face login."
        )
    try:
        login(token=token, add_to_git_credential=True)
        print("Hugging Face login successful.")
    except Exception as exc:
        raise RuntimeError("Hugging Face login failed.") from exc

def load_jsonl_data(path: str) -> Dataset:
    jsonl_path = Path(path)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL file not found: {jsonl_path}")

    data = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                log_warning(f"Skipping malformed line {line_number}: {exc}")
                continue

            query = item.get("question")
            answer = item.get("answer")
            if query is None or answer is None:
                log_warning(
                    f"Line {line_number} missing 'question' or 'answer'. Skipping entry."
                )
                continue

            text = (
                f"<|im_start|>user\n{query}<|im_end|>\n"
                f"<|im_start|>assistant\n{json.dumps(answer, ensure_ascii=False)}<|im_end|>"
            )
            data.append(text)

    if not data:
        raise ValueError(f"No valid samples could be loaded from {jsonl_path}")

    return Dataset.from_dict({"text": data})

def tokenize_fn(examples, tokenizer, max_length):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )

def push_lora_model(base_model_id: str, adapter_dir: str, repo_id: str) -> None:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise EnvironmentError("HF_TOKEN is not set. Please login before pushing to the hub.")

    adapter_path = Path(adapter_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_path}")

    base_model = None
    merged_model = None

    try:
        tok = AutoTokenizer.from_pretrained(base_model_id, use_fast=True, token=token)
        base_model = AutoModelForCausalLM.from_pretrained(base_model_id, token=token)
        merged_model = PeftModel.from_pretrained(base_model, adapter_path).merge_and_unload()
        print("Model merge completed.")
    except Exception as exc:
        raise RuntimeError("Failed to load or merge model artifacts.") from exc

    print(f"Pushing merged model to {repo_id}...")
    try:
        merged_model.push_to_hub(repo_id, token=token, safe_serialization=True, max_shard_size="2GB")
        tok.push_to_hub(repo_id, token=token)
        print("Upload finished successfully.")
    except Exception as exc:
        raise RuntimeError("Uploading merged model to Hugging Face failed.") from exc
    finally:
        del merged_model
        if base_model is not None:
            del base_model

def main():
    try:
        safe_hf_login()
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return

    print("Loading data...")
    try:
        dataset = load_jsonl_data(JSONL_PATH)
        print(f"Dataset size: {len(dataset)}")
    except (OSError, ValueError) as exc:
        log_warning(f"Dataset preparation failed: {exc}")
        return

    try:
        hf_token = get_hf_token()
    except EnvironmentError as exc:
        log_warning(str(exc))
        return

    print("Setting up model and tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            token=hf_token,
            use_fast=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            quantization_config=bnb_config,
            device_map="auto",
            token=hf_token,
        )

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )

        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    except Exception as exc:
        log_warning(f"Model or tokenizer initialization failed: {exc}")
        return

    try:
        tokenized_dataset = dataset.map(
            lambda x: tokenize_fn(x, tokenizer, MAX_SEQ_LENGTH),
            batched=True,
            remove_columns=dataset.column_names,
        )
        print("Data preprocessing completed.")
    except Exception as exc:
        log_warning(f"Tokenization failed: {exc}")
        return

    try:
        output_dir = Path(OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        log_warning(f"Unable to create output directory: {exc}")
        return

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_steps=10,
        weight_decay=0.01,
        logging_steps=5,
        save_steps=50,
        save_total_limit=1,
        report_to="none",
        fp16=False,
        bf16=True,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    print("Starting training...")
    try:
        trainer.train()
        print(f"Training completed! Model saved to {OUTPUT_DIR}")
    except Exception as exc:
        log_warning(f"Training failed: {exc}")
        return

    final_model_dir = Path(OUTPUT_DIR) / "final_model"
    try:
        model.save_pretrained(final_model_dir)
        tokenizer.save_pretrained(final_model_dir)
        print(f"Artifacts saved to {final_model_dir}")
    except OSError as exc:
        log_warning(f"Failed to save model artifacts: {exc}")
        return

    # Upload to Hugging Face
    try:
        push_lora_model(MODEL_NAME, str(final_model_dir), TARGET_REPO)
    except Exception as exc:
        print(f"[ERROR] {exc}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log_warning("Training interrupted by user.")
