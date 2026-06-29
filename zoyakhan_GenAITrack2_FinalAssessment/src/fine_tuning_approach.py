import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_clinical_qa.jsonl"


def print_finetuning_report() -> None:
    print("=== Fine-Tuning Approach for Clinical Domain Adaptation ===\n")
    print("1) Objective")
    print(
        "- Adapt a pre-trained instruction model to clinical Q&A style: precise, "
        "terminology-aware, evidence-conscious answers."
    )
    print("\n2) Dataset")
    print(f"- Synthetic training file: {DATA_PATH}")
    print("- Format: JSONL with instruction, input, output fields.")
    print("- Strategy: keep examples short, diverse by specialty, and safety-aware.")

    print("\n3) Example HuggingFace Training Script (reference)")
    print(
        """
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments

model_name = "microsoft/Phi-3-mini-4k-instruct"  # example
dataset = load_dataset("json", data_files="data/synthetic_clinical_qa.jsonl")["train"]
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

def format_row(row):
    text = (
        f"<|system|>You are a safe clinical assistant.<|end|>"
        f"<|user|>{row['instruction']}\\n{row['input']}<|end|>"
        f"<|assistant|>{row['output']}<|end|>"
    )
    out = tokenizer(text, truncation=True, max_length=1024)
    out["labels"] = out["input_ids"].copy()
    return out

tokenized = dataset.map(format_row, remove_columns=dataset.column_names)

args = TrainingArguments(
    output_dir="outputs/clinical-ft",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    learning_rate=2e-5,
    logging_steps=10,
    save_steps=50,
    fp16=True,
    report_to="none"
)

trainer = Trainer(model=model, args=args, train_dataset=tokenized)
trainer.train()
trainer.save_model("outputs/clinical-ft/final")
"""
    )

    print("\n4) Evaluation Plan")
    print("- Automatic metrics: exactness of key clinical terms, response length control.")
    print("- Human review: factual consistency, safety language, guideline alignment.")
    print("- Failure probes: contradictory evidence, missing patient data, drug safety edge-cases.")

    print("\n5) Safety + Governance")
    print("- Exclude PHI from training data.")
    print("- Keep model as decision support, not autonomous decision-maker.")
    print("- Add confidence and uncertainty wording policy.")


def preview_dataset(n: int = 3) -> None:
    print("\n=== Dataset Preview ===")
    with DATA_PATH.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if i > n:
                break
            row = json.loads(line)
            print(f"\nSample {i}")
            print(f"Instruction: {row['instruction']}")
            print(f"Input: {row['input']}")
            print(f"Output: {row['output']}")


if __name__ == "__main__":
    print_finetuning_report()
    preview_dataset()
