#!/bin/bash
# Resume script for FunctionGemma fine-tuning project
# Run this to check status and continue workflow

JOB_ID="6952445074100871415c1333"
MODEL_REPO="blocks3k/functiongemma-mobile-actions"

echo "=========================================="
echo "FunctionGemma Fine-Tuning Status Check"
echo "=========================================="
echo ""

# Check job status
echo "Checking job status..."
STATUS=$(hf jobs inspect $JOB_ID 2>/dev/null | grep -o '"stage": "[^"]*"' | cut -d'"' -f4)

if [ -z "$STATUS" ]; then
    echo "Could not fetch job status. Check manually:"
    echo "  https://huggingface.co/jobs/blocks3k/$JOB_ID"
else
    echo "Job Status: $STATUS"
    echo "Job URL: https://huggingface.co/jobs/blocks3k/$JOB_ID"
fi

echo ""
echo "=========================================="

if [ "$STATUS" = "COMPLETED" ]; then
    echo "Training complete! Next steps:"
    echo ""
    echo "1. Download the model:"
    echo "   huggingface-cli download $MODEL_REPO --local-dir ./functiongemma-mobile-actions"
    echo ""
    echo "2. Test the model:"
    echo "   uv run test_model.py"
    echo ""
    echo "3. Convert to LiteRT for Android:"
    echo "   uv run convert_to_litertlm.py"
elif [ "$STATUS" = "RUNNING" ]; then
    echo "Training still in progress..."
    echo "Check logs: hf jobs logs $JOB_ID"
elif [ "$STATUS" = "FAILED" ]; then
    echo "Training failed. Check logs:"
    echo "  hf jobs logs $JOB_ID"
    echo ""
    echo "To restart training (optimized for A100):"
    echo '  hf jobs uv run --flavor a100-large --timeout 2h --secrets HF_TOKEN -d https://huggingface.co/datasets/burtenshaw/function-gemma-tuning/resolve/main/sft-tool-calling.py -- --dataset-config default --max-steps 4800 --per-device-train-batch-size 16 --gradient-accumulation-steps 2 --dtype bfloat16 --push-to-hub --hub-model-id blocks3k/functiongemma-mobile-actions'
else
    echo "Unknown status. Check the job URL manually."
fi
