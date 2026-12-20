
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"

# Step 1: Verify CUDA availability

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch version:", torch.__version__)
print("CUDA version:", torch.version.cuda)

total_vram = torch.cuda.get_device_properties(0).total_memory

print(f"Total GPU VRAM: {total_vram / 1024**3:.2f} GB")


# Step 2: Configure 4-bit quantization

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)


# Step 3: Load tokenizer

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token


# Step 4: Load quantized Llama model

print("\nLoading Llama model in 4-bit...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    device_map="auto",
    low_cpu_mem_usage=True,
    use_kernels=False,
    attn_implementation="sdpa"
)

model.eval()


print("\nModel loaded successfully!")


# Step 5: Verify 4-bit quantization

is_quantized = getattr(model, "is_loaded_in_4bit", False)

print("4-bit quantization:", is_quantized)

if not is_quantized:
    raise RuntimeError("Model was not loaded in 4-bit.")

print(
    "Device map:",
    getattr(model, "hf_device_map", "Not available")
)

print(
    "Model device:",
    model.get_input_embeddings().weight.device
)

# Verify parameter placement
parameter_devices = {
    str(param.device) for param in model.parameters()
}

print("Parameter devices:", parameter_devices)

# Step 6: Check memory consumption

print(
    f"Model memory footprint: "
    f"{model.get_memory_footprint() / 1024**3:.2f} GB"
)

print(
    f"GPU memory allocated: "
    f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
)

print(
    f"GPU memory reserved: "
    f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB"
)

free_memory, total_memory = torch.cuda.mem_get_info()

print(
    f"Available GPU memory: "
    f"{free_memory / 1024**3:.2f} GB"
)


# Step 7: Prepare inference test

print("\nRunning inference test...")

messages = [
    {
        "role": "user",
        "content": "Explain Python in one sentence."
    }
]

input_device = model.get_input_embeddings().weight.device

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_tensors="pt",
    return_dict=True
).to(input_device)


# Step 8: Generate response

with torch.inference_mode():

    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id
    )


# Step 9: Decode generated response

response = outputs[0][inputs["input_ids"].shape[-1]:]

decoded_response = tokenizer.decode(
    response,
    skip_special_tokens=True
).strip()

if not decoded_response:
    raise RuntimeError("Model generated an empty response.")

print("\nTest response:")
print(decoded_response)


# Step 10: Final verification

print(
    f"\nPeak GPU memory allocated: "
    f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB"
)

print("\n4-bit quantization test PASSED.")
