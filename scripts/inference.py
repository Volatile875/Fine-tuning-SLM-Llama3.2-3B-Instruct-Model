"""Quick CLI chat with the fine-tuned adapter (smoke test for the model).

Run from repo root:  python scripts/inference.py
"""

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL = "meta-llama/Llama-3.2-3B-Instruct"
ADAPTER_PATH = "outputs/final_adapter"
SYSTEM_PROMPT = (
    "You are NovaTech's HR assistant. Answer questions accurately "
    "based on NovaTech Solutions' HR policies."
)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required.")

quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, quantization_config=quant, device_map={"": 0},
    low_cpu_mem_usage=True, use_kernels=False, attn_implementation="sdpa",
)
model = PeftModel.from_pretrained(base, ADAPTER_PATH).eval()

history = [{"role": "system", "content": SYSTEM_PROMPT}]
print("Chat with the model. Type 'exit' to quit.")
while True:
    q = input("\nYou: ").strip()
    if q.lower() in {"exit", "quit"}:
        break
    if not q:
        continue
    history.append({"role": "user", "content": q})
    inputs = tokenizer.apply_chat_template(
        history, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    ).to("cuda:0")
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=200, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    answer = tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
    print("Bot:", answer)
    history.append({"role": "assistant", "content": answer})
