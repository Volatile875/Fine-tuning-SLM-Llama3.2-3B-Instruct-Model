# Llama 3.2 3B Instruct – QLoRA Fine-Tuning

This project implements a memory-efficient fine-tuning pipeline for Meta's Llama 3.2 3B Instruct model using Quantized Low-Rank Adaptation (QLoRA). The primary objective is to adapt a pretrained Large Language Model (LLM) to domain-specific knowledge and improve its text-generation capabilities using custom conversational datasets.

The implementation is designed for resource-constrained environments, targeting an NVIDIA RTX 500 Ada Generation Laptop GPU with 4 GB VRAM.

## Key Features

- Parameter-Efficient Fine-Tuning (PEFT).
- QLoRA with 4-bit NF4 quantization.
- Custom JSONL dataset preprocessing.
- Native Llama chat template integration.
- Assistant-only loss masking.
- Memory-efficient training with gradient checkpointing.
- LoRA adapter saving and loading.
- Model inference and performance evaluation.
- Comparative evaluation against fine-tuned Qwen models.

## Technology Stack

Python, PyTorch, Hugging Face Transformers, PEFT, BitsAndBytes, Accelerate, CUDA and NVIDIA GPU.

## Project Objective

To explore the feasibility of fine-tuning domain-specific Large Language Models on consumer-grade hardware while minimizing computational requirements and maintaining text-generation quality.

## References

- [Meta Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
- [QLoRA Research Paper](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)
## Chat App (FastAPI + HTML5/CSS)

A responsive browser chat UI served by a FastAPI backend that loads the 4-bit base model plus `outputs/final_adapter` once at startup.

```bash
pip install -r requirements.txt
python -m uvicorn app.server:app --port 8000
```

Open http://localhost:8000 (API docs at `/docs`).

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | model status (`loading` / `ready` / `error`) |
| `POST /api/chat` | streaming (SSE) reply, token by token |
| `POST /api/chat/sync` | non-streaming JSON reply |

`python scripts/inference.py` gives a terminal chat for quick checks.


## Fine-Tuning Pipeline – Steps in Running Order

Run every command from the repo root (`Fine-tuning/`) in PowerShell.

### Step 1 – Activate the virtual environment and install dependencies
```powershell
venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 – Log in to Hugging Face (one time)
Llama 3.2 is a gated model: accept the licence on its Hugging Face page, then:
```powershell
huggingface-cli login
```

### Step 3 – Check the hardware (GPU, VRAM, RAM)
```powershell
python scripts/check_gpu.py
```
CUDA must report `True`; training needs an NVIDIA GPU.

### Step 4 – Smoke-test 4-bit quantization
Confirms the base model loads in 4-bit NF4 within your VRAM.
```powershell
python scripts/test_quantization.py
```

### Step 5 – Build the dataset from the HR source file
Cleans `hr_dataset.json` and writes `dataset/cleaned.json`, `train.json`, `test.json`
(per-topic split: 6 train / 2 test questions, seed 42).
```powershell
python scripts/prepare_dataset.py "C:/path/to/hr_dataset.json"
```

### Step 6 – Validate the dataset
Checks the chat format, roles, empty or duplicate rows, and that train and test do not overlap.
```powershell
python scripts/validate_dataset.py
```

### Step 7 – Fine-tune (QLoRA)
Trains on `dataset/train.json` (a small validation slice is held out), saves checkpoints to
`outputs/llama-3.2-3b-company/` and the final adapter plus `training_metrics.json` to `outputs/final_adapter/`.
```powershell
python scripts/train.py
```

### Step 8 – Evaluate on the unseen test set
Generates answers for `dataset/test.json` and writes `outputs/evaluation_results.json`.
```powershell
python scripts/evaluate.py
```

### Step 9 – Chat with the model in the terminal (smoke test)
```powershell
python scripts/inference.py
```

### Step 10 – Run the web chat app
```powershell
python -m uvicorn app.server:app --port 8000
```
Open http://localhost:8000.

> If you change the data or the system prompt, repeat from Step 5. The prompt must be identical in
> `scripts/prepare_dataset.py`, `scripts/inference.py` and `app/server.py`.
> To only run the already-trained model, do Step 1 and Step 10.
