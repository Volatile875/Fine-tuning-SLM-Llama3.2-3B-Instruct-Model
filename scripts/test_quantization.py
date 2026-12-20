
import torch
import bitsandbytes as bnb

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"

print("GPU:", torch.cuda.get_device_name(0))

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

# 4-bit quantization configuration

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("\nLoading Llama model in 4-bit...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map={"": 0},
    low_cpu_mem_usage=True
)

print("\nModel loaded successfully!")

print("Quantization:", model.is_quantized)

print(
    "GPU memory allocated:",
    round(torch.cuda.memory_allocated(0) / 1024**3, 2),
    "GB"
)

# Small generation test

messages = [
    {
        "role": "user",
        "content": "Explain Python in one sentence."
    }
]

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_tensors="pt",
    return_dict=True
).to("cuda:0")

with torch.inference_mode():

    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id
    )

response = outputs[0][inputs["input_ids"].shape[-1]:]

print("\nTest response:")
print(tokenizer.decode(response, skip_special_tokens=True))

print("\n4-bit quantization test PASSED.")
