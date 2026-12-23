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
