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
"""
Convert fine-tuned LoRA model to LiteRT (.tflite) format for Android deployment.

Steps:
1. Merge LoRA adapters into base model
2. Convert to LiteRT format using ai-edge-torch
3. Quantize for mobile (int8)
"""

import torch
import os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Configuration
BASE_MODEL_ID = "google/functiongemma-270m-it"
ADAPTER_PATH = "./functiongemma-mobile-actions"
OUTPUT_DIR = "./functiongemma-litertlm"
MERGED_MODEL_PATH = "./functiongemma-merged"


def merge_lora_weights():
    """Merge LoRA adapters into base model."""
    print("=" * 50)
    print("Step 1: Merging LoRA weights into base model")
    print("=" * 50)

    print(f"Loading base model: {BASE_MODEL_ID}")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float32,
    )

    print(f"Loading LoRA adapter: {ADAPTER_PATH}")
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

    print("Merging weights...")
    merged_model = model.merge_and_unload()

    print(f"Saving merged model to: {MERGED_MODEL_PATH}")
    merged_model.save_pretrained(MERGED_MODEL_PATH)

    # Also save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
    tokenizer.save_pretrained(MERGED_MODEL_PATH)

    print("Merge complete!")
    return merged_model


def convert_to_litertlm():
    """Convert merged model to LiteRT format."""
    print("\n" + "=" * 50)
    print("Step 2: Converting to LiteRT format")
    print("=" * 50)

    try:
        import ai_edge_torch
        from ai_edge_torch.generative.quantize import quant_recipes
    except ImportError:
        print("ERROR: ai-edge-torch not installed properly.")
        print("For Gemma models, you may need the specific Google conversion tools.")
        print("\nAlternative: Use Google's official Gemma conversion:")
        print("  https://github.com/google-ai-edge/ai-edge-torch")
        return None

    print(f"Loading merged model from: {MERGED_MODEL_PATH}")
    model = AutoModelForCausalLM.from_pretrained(
        MERGED_MODEL_PATH,
        torch_dtype=torch.float32,
    )
    model.eval()

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Convert with quantization
    print("Converting to LiteRT with int8 quantization...")

    # Sample input for tracing
    sample_input = torch.randint(0, 1000, (1, 128))

    try:
        # Convert using ai-edge-torch
        edge_model = ai_edge_torch.convert(
            model,
            sample_args=(sample_input,),
            quant_config=quant_recipes.full_int8_dynamic_recipe(),
        )

        output_path = Path(OUTPUT_DIR) / "functiongemma-mobile-actions.tflite"
        edge_model.export(str(output_path))
        print(f"Saved LiteRT model to: {output_path}")

        # Get file size
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"Model size: {size_mb:.1f} MB")

        return output_path

    except Exception as e:
        print(f"Conversion error: {e}")
        print("\nFor Gemma models, try the official conversion script:")
        print("  python -m ai_edge_torch.generative.examples.gemma.convert_gemma_to_tflite")
        return None


def main():
    print("LiteRT Conversion Pipeline for Android Deployment")
    print("=" * 50)
    print(f"Base model: {BASE_MODEL_ID}")
    print(f"LoRA adapter: {ADAPTER_PATH}")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 50 + "\n")

    # Check if adapter exists
    if not Path(ADAPTER_PATH).exists():
        print(f"ERROR: Adapter not found at {ADAPTER_PATH}")
        print("Please download the fine-tuned model first:")
        print(f"  huggingface-cli download blocks3k/functiongemma-mobile-actions --local-dir {ADAPTER_PATH}")
        return

    # Step 1: Merge LoRA weights
    merge_lora_weights()

    # Step 2: Convert to LiteRT
    result = convert_to_litertlm()

    if result:
        print("\n" + "=" * 50)
        print("CONVERSION COMPLETE!")
        print("=" * 50)
        print(f"LiteRT model saved to: {result}")
        print("\nTo use on Android:")
        print("  1. Copy .tflite file to app/src/main/assets/")
        print("  2. Use LiteRT (TFLite) interpreter in your app")
        print("  3. See: https://ai.google.dev/edge/litert/android")
    else:
        print("\n" + "=" * 50)
        print("MANUAL CONVERSION REQUIRED")
        print("=" * 50)
        print(f"Merged model saved to: {MERGED_MODEL_PATH}")
        print("\nUse Google's official Gemma conversion tool:")
        print("  git clone https://github.com/google-ai-edge/ai-edge-torch")
        print("  cd ai-edge-torch")
        print(f"  python -m ai_edge_torch.generative.examples.gemma.convert_to_tflite \\")
        print(f"    --checkpoint_path {MERGED_MODEL_PATH} \\")
        print(f"    --output_path {OUTPUT_DIR}/model.tflite \\")
        print(f"    --quantize")


if __name__ == "__main__":
    main()
