'''Main QLoRA fine-tuning script (Llama 3.2 3B Instruct, NovaTech HR data)

Run from the repo root:  python scripts/train.py

1. Load the training conversations from dataset/train.json.
2. Extract assistant responses and their preceding context.
3. Create a small validation split from the training data.
4. Load Llama 3.2 3B Instruct in 4-bit NF4.
5. Prepare the model for k-bit training.
6. Apply LoRA adapters.
7. Execute training.
8. Save the final adapter and training metrics to outputs/final_adapter.
'''



import json
import torch

from pathlib import Path
from datasets import Dataset  # type: ignore[import-untyped]

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"

TRAIN_PATH = "dataset/train.json"

OUTPUT_DIR = "./outputs/llama-3.2-3b-company"

FINAL_DIR = "outputs/final_adapter"

MAX_LENGTH = 256

EPOCHS = 4

BATCH_SIZE = 1

GRADIENT_ACCUMULATION = 16

LEARNING_RATE = 2e-4

LORA_R = 16

LORA_ALPHA = 32

LORA_DROPOUT = 0.05

SEED = 42

MAX_STEPS = -1  # -1 = train for EPOCHS

# ==========================================
# 2. CHECK CUDA
# ==========================================

if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA GPU is required for this QLoRA configuration."
    )

print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 3. LOAD TRAINING DATA
# ==========================================

with open(TRAIN_PATH, "r", encoding="utf-8") as f:

    conversations = json.load(f)

print("Training conversations:", len(conversations))


# ==========================================
# 4. CONVERT CONVERSATIONS TO EXAMPLES
# ==========================================

examples = []

for conversation in conversations:

    messages = conversation["messages"]

    for index, message in enumerate(messages):

        if message["role"] != "assistant":
            continue

        # Ignore assistant responses without prior user input.

        previous_messages = messages[:index]

        if not any(
            m["role"] == "user"
            for m in previous_messages
        ):
            continue

        prompt_messages = previous_messages

        answer = message["content"]

        examples.append({
            "prompt_messages": prompt_messages,
            "answer": answer
        })


print("Assistant training examples:", len(examples))


# ==========================================
# 5. SPLIT TRAIN / VALIDATION
# ==========================================

dataset = Dataset.from_list(examples)

split = dataset.train_test_split(
    test_size=0.10,
    seed=SEED
)

train_dataset = split["train"]

eval_dataset = split["test"]

print("Train examples:", len(train_dataset))
print("Validation examples:", len(eval_dataset))


# ==========================================
# 6. LOAD TOKENIZER
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID
)

if tokenizer.pad_token is None:

    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"


# ==========================================
# 7. TOKENIZATION
# ==========================================


def preprocess(example):

    # Step 1: Format the prompt as plain text.
    prompt_text = tokenizer.apply_chat_template(
        example["prompt_messages"],
        tokenize=False,
        add_generation_prompt=True
    )

    # Step 2: Construct the complete conversation.
    full_messages = example["prompt_messages"] + [
        {
            "role": "assistant",
            "content": example["answer"]
        }
    ]

    # Step 3: Format the complete conversation as plain text.
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False
    )

    # Step 4: Tokenize the prompt.
    prompt_encoded = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False
    )

    # Step 5: Tokenize the complete conversation.
    full_encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_LENGTH,
        return_attention_mask=True
    )

    # Step 6: Extract standard Python integer lists.
    prompt_ids = [int(token) for token in prompt_encoded["input_ids"]]
    input_ids = [int(token) for token in full_encoded["input_ids"]]
    attention_mask = [
        int(value) for value in full_encoded["attention_mask"]
    ]

    # Step 7: Calculate the prompt length.
    prompt_length = min(
        len(prompt_ids),
        len(input_ids)
    )

    # Verify that prompt tokens match the full conversation.
    if input_ids[:prompt_length] != prompt_ids[:prompt_length]:
        raise ValueError(
            "Prompt token alignment failed."
        )

    # Step 8: Create independent training labels.
    labels = input_ids.copy()

    # Calculate loss only on assistant response tokens.
    labels[:prompt_length] = [-100] * prompt_length

    # Step 9: Return Arrow-compatible Python lists.
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


# =====================================================
# PREPROCESSING SANITY CHECK
# =====================================================

print("\nChecking preprocessing output...")

sample = preprocess(train_dataset[0])

for key, value in sample.items():

    assert isinstance(value, list), (
        f"{key} must be a Python list."
    )

    assert all(isinstance(v, int) for v in value), (
        f"{key} contains non-integer values."
    )

    print(
        f"{key}: {type(value).__name__}, "
        f"length={len(value)}, "
        f"element_type={type(value[0]).__name__ if value else 'empty'}"
    )

assert (
    len(sample["input_ids"])
    == len(sample["attention_mask"])
    == len(sample["labels"])
), "Tokenized sequence lengths do not match."

print("Preprocessing sanity check PASSED.")


# =====================================================
# TOKENIZE TRAINING AND VALIDATION DATASETS
# =====================================================

print("\nTokenizing examples...")

original_train_count = len(train_dataset)
original_eval_count = len(eval_dataset)

train_dataset = train_dataset.map(
    preprocess,
    remove_columns=train_dataset.column_names,
    load_from_cache_file=False,
    desc="Tokenizing training dataset"
)

eval_dataset = eval_dataset.map(
    preprocess,
    remove_columns=eval_dataset.column_names,
    load_from_cache_file=False,
    desc="Tokenizing validation dataset"
)


# =====================================================
# REMOVE EXAMPLES WITHOUT ASSISTANT RESPONSE TOKENS
# =====================================================

train_dataset = train_dataset.filter(
    lambda x: any(v != -100 for v in x["labels"])
)

eval_dataset = eval_dataset.filter(
    lambda x: any(v != -100 for v in x["labels"])
)

if len(train_dataset) == 0 or len(eval_dataset) == 0:
    raise ValueError(
        "No valid training or validation examples remain."
    )


# =====================================================
# FINAL TOKENIZATION SUMMARY
# =====================================================

print("\nTokenization completed successfully.")

print(f"Original training examples: {original_train_count}")
print(f"Valid training examples: {len(train_dataset)}")
print(
    f"Removed training examples: "
    f"{original_train_count - len(train_dataset)}"
)

print(f"Original validation examples: {original_eval_count}")
print(f"Valid validation examples: {len(eval_dataset)}")
print(
    f"Removed validation examples: "
    f"{original_eval_count - len(eval_dataset)}"
)

print("Dataset is ready for fine-tuning.")



# ==========================================
# 8. CONFIGURE 4-BIT QUANTIZATION
# ==========================================

print("\nConfiguring NF4 quantization...")



compute_dtype = (
    torch.bfloat16
    if torch.cuda.is_bf16_supported()
    else torch.float16
)

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=compute_dtype
)


# ==========================================
# 9. LOAD LLAMA MODEL
# ==========================================

print("\nLoading Llama model...")

model = AutoModelForCausalLM.from_pretrained(

    MODEL_ID,

    quantization_config=quantization_config,

    device_map={"": 0},

    low_cpu_mem_usage=True,
    use_kernels=False,
    attn_implementation="sdpa"

)

model.config.use_cache = False

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True
)


# ==========================================
# 11. APPLY LoRA
# ==========================================




lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ],
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()


# ==========================================
# 12. DATA COLLATOR
# ==========================================

data_collator = DataCollatorForSeq2Seq(

    tokenizer=tokenizer,

    padding=True,

    label_pad_token_id=-100,

    return_tensors="pt"

)


# ==========================================
# 13. TRAINING ARGUMENTS
# ==========================================

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    num_train_epochs=EPOCHS,

    per_device_train_batch_size=BATCH_SIZE,

    per_device_eval_batch_size=1,

    gradient_accumulation_steps=GRADIENT_ACCUMULATION,

    learning_rate=LEARNING_RATE,

    max_steps=MAX_STEPS,

    weight_decay=0.01,

    warmup_steps=1,

    logging_steps=2,

    eval_strategy="epoch",

    save_strategy="epoch",

    load_best_model_at_end=True,

    metric_for_best_model="eval_loss",

    greater_is_better=False,

    save_total_limit=2,

    fp16=False,

    bf16=False,

    gradient_checkpointing=True,

    optim="adamw_torch",

    dataloader_num_workers=0,

    report_to="none",

    remove_unused_columns=False,

    seed=SEED

)


# ==========================================
# 14. INITIALIZE TRAINER
# ==========================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=eval_dataset,

    data_collator=data_collator

)


# ==========================================
# 15. START TRAINING
# ==========================================

print("\nStarting QLoRA fine-tuning...")

torch.cuda.empty_cache()

trainer.train()


# ==========================================
# 16. SAVE FINAL ADAPTER
# ==========================================

Path(FINAL_DIR).mkdir(
    parents=True,
    exist_ok=True
)

trainer.model.save_pretrained(FINAL_DIR)

tokenizer.save_pretrained(FINAL_DIR)


# ==========================================
# 17. SAVE TRAINING METRICS
# ==========================================

with open(
    f"{FINAL_DIR}/training_metrics.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        trainer.state.log_history,
        f,
        indent=2
    )


print("\n===================================")
print("QLORA FINE-TUNING COMPLETED")
print("===================================")

print("Saved adapter:", FINAL_DIR)

print(
    "Peak GPU memory:",
    round(torch.cuda.max_memory_allocated(0) / 1024**3, 2),
    "GB"
)
