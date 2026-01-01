#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch",
#   "transformers",
#   "peft",
#   "accelerate",
#   "sentencepiece",
#   "protobuf",
# ]
# ///
"""Test fine-tuned functiongemma model on Apple Silicon"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Use MPS (Metal) on Apple Silicon
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

# Load base model and tokenizer
base_model_id = "google/functiongemma-270m-it"
adapter_path = "./functiongemma-mobile-actions"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(adapter_path)

print("Loading base model...")
# Use float32 on MPS to avoid numerical issues
model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.float32,
)
model = model.to(device)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, adapter_path)
model.eval()

# Test prompt - mobile action style
messages = [
    {
        "role": "user",
        "content": "Open the settings app and turn on wifi"
    }
]

print("\n" + "="*50)
print("Input:", messages[0]["content"])
print("="*50)

# Format with chat template
input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(input_text, return_tensors="pt").to(device)

# Generate with greedy decoding (more stable on MPS)
print("\nGenerating...")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )

# Decode and print
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("\nResponse:")
print(response)
