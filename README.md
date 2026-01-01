# FunctionGemma Fine-Tuning for Mobile Actions

Fine-tuned `google/functiongemma-270m-it` on `google/mobile-actions` dataset for tool-calling on Android devices.

## Current Status

- Fine-tuned LoRA adapter: `blocks3k/functiongemma-mobile-actions`
- Merged model: `./functiongemma-merged/`
- LiteRT output: `./functiongemma-litertlm/functiongemma-mobile-actions_q8_ekv1024.litertlm` (271 MB)

## Android Deployment

Copy the `.litertlm` file to your Android app's assets folder:

```bash
cp functiongemma-litertlm/functiongemma-mobile-actions_q8_ekv1024.litertlm /path/to/app/src/main/assets/
```

Use with [Google AI Edge Gallery](https://play.google.com/store/apps/details?id=com.google.ai.edge.gallery) or the LiteRT LLM Inference API.

## Conversion Pipeline

### 1. Download LoRA adapter

```bash
huggingface-cli download blocks3k/functiongemma-mobile-actions --local-dir ./functiongemma-mobile-actions
```

### 2. Merge LoRA weights into base model

```bash
uv run convert_to_litertlm.py
```

### 3. Convert to LiteRT via Docker

The `ai-edge-torch` package requires Linux x86_64. Use Docker on macOS/ARM:

```bash
docker build --platform linux/amd64 -t functiongemma-converter .

docker run --platform linux/amd64 --rm \
  -v $(pwd)/functiongemma-merged:/app/functiongemma-merged:ro \
  -v $(pwd)/functiongemma-litertlm:/app/output \
  functiongemma-converter
```

### Conversion Output

| Property | Value |
|----------|-------|
| Output File | `functiongemma-mobile-actions_q8_ekv1024.litertlm` |
| Size | 271 MB |
| Quantization | int8 dynamic (`q8`) |
| KV Cache Length | 1024 tokens (`ekv1024`) |
| Arithmetic Ops | 50.776 billion |

## Training Details

| Parameter | Value |
|-----------|-------|
| Base Model | `google/functiongemma-270m-it` |
| Dataset | `google/mobile-actions` (default config) |
| Method | QLoRA (4-bit quantization) |
| Steps | 4800 (~2 epochs) |
| Batch Size | 1 (gradient accumulation: 4) |
| Learning Rate | 2e-4 |
| Hardware | A10G-large |

## Re-run Training

```bash
hf jobs uv run https://huggingface.co/datasets/burtenshaw/function-gemma-tuning/resolve/main/sft-tool-calling.py \
  --flavor a10g-large \
  --secrets HF_TOKEN \
  -- \
  --dataset-config default \
  --max-steps 4800 \
  --push-to-hub \
  --hub-model-id blocks3k/functiongemma-mobile-actions
```

## Files

| File | Purpose |
|------|---------|
| `Dockerfile` | Docker image for LiteRT conversion |
| `convert_docker.py` | Conversion script (runs inside Docker) |
| `convert_to_litertlm.py` | Merge LoRA weights into base model |
| `test_model.py` | Test model locally on Apple Silicon |

## Expected Results

The model parses natural language commands into structured function calls:

```
"Turn on wifi" → <start_function_call>call:turn_on_wifi{}<end_function_call>
```

## Reference

- [FunctionGemma Colab Notebook](https://colab.research.google.com/github/google-gemini/gemma-cookbook/blob/main/FunctionGemma/%5BFunctionGemma%5DFinetune_FunctionGemma_270M_for_Mobile_Actions_with_Hugging_Face.ipynb)
- [LiteRT Android Guide](https://ai.google.dev/edge/litert/android)
