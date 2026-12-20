"""
Purpose: Load your fine-tuned adapter and test 
it against the 17 unseen conversations.

This script generates answers using the original user
questions compares them with expected answers.
"""


import json
import torch

from pathlib import Path

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import PeftModel


# ==========================================
# CONFIGURATION
# ==========================================

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

ADAPTER_PATH = "outputs/final_adapter"

TEST_PATH = "dataset/test.json"

OUTPUT_PATH = "outputs/evaluation_results.json"

MAX_NEW_TOKENS = 200


# ==========================================
# LOAD MODEL
# ==========================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required.")

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER_PATH
)

print("Loading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=quant_config,
    device_map={"": 0},
    low_cpu_mem_usage=True,
    use_kernels=False,
    attn_implementation="sdpa"
)

print("Loading fine-tuned adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

model.eval()


# ==========================================
# LOAD TEST DATA
# ==========================================

with open(TEST_PATH, "r", encoding="utf-8") as f:

    test_records = json.load(f)


# ==========================================
# GENERATE ANSWERS
# ==========================================

def generate_answer(messages):

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    ).to("cuda:0")

    with torch.inference_mode():

        outputs = model.generate(

            **inputs,

            max_new_tokens=MAX_NEW_TOKENS,

            do_sample=False,

            pad_token_id=tokenizer.pad_token_id,

            eos_token_id=tokenizer.eos_token_id

        )

    generated = outputs[
        0
    ][
        inputs["input_ids"].shape[-1]:
    ]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True
    )


# ==========================================
# EVALUATION
# ==========================================

results = []

for index, conversation in enumerate(test_records):

    messages = conversation["messages"]

    # Test each assistant response using its preceding context.

    for position, message in enumerate(messages):

        if message["role"] != "assistant":
            continue

        prompt = messages[:position]

        if not any(m["role"] == "user" for m in prompt):
            continue

        expected = message["content"]

        predicted = generate_answer(prompt)

        result = {
            "conversation": index + 1,
            "question_context": prompt,
            "expected_answer": expected,
            "predicted_answer": predicted
        }

        results.append(result)

        print("\nConversation:", index + 1)
        print("\nExpected:", expected)
        print("\nPredicted:", predicted)
        print("-" * 60)


# ==========================================
# SAVE RESULTS
# ==========================================

Path("outputs").mkdir(
    parents=True,
    exist_ok=True
)

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=2,
        ensure_ascii=False
    )


print("\nEvaluation completed.")

print("Total evaluated answers:", len(results))

print("Results saved:", OUTPUT_PATH)
