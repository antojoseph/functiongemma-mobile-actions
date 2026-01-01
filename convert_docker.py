#!/usr/bin/env python3
"""Convert merged FunctionGemma 270M model to LiteRT format using ai-edge-torch Gemma 3 utilities."""

import os
from pathlib import Path

MERGED_MODEL_PATH = "/app/functiongemma-merged"
OUTPUT_DIR = "/app/output"

# FunctionGemma metadata for the LiteRT model (must match Colab notebook format)
LLM_METADATA = r"""start_token: {
    token_ids: {
        ids: [ 2 ]
    }
}
stop_tokens: {
    token_str: "<end_of_turn>"
}
stop_tokens: {
    token_str: "<start_function_response>"
}
llm_model_type: {
    function_gemma: {}
}
"""


def convert_to_litertlm():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Write metadata file to /tmp for write access
    metadata_path = "/tmp/base_llm_metadata.textproto"
    with open(metadata_path, "w") as f:
        f.write(LLM_METADATA)

    try:
        from ai_edge_torch.generative.examples.gemma3 import gemma3
        from ai_edge_torch.generative.utilities import converter
        from ai_edge_torch.generative.utilities.export_config import ExportConfig
        from ai_edge_torch.generative.layers import kv_cache

        print("Loading merged Gemma 3 270M model...")
        pytorch_model = gemma3.build_model_270m(MERGED_MODEL_PATH)

        print("Setting up export configuration...")
        export_config = ExportConfig()
        export_config.kvcache_layout = kv_cache.KV_LAYOUT_TRANSPOSED
        export_config.mask_as_input = True

        tokenizer_path = os.path.join(MERGED_MODEL_PATH, "tokenizer.model")

        print("Converting to LiteRT-LM format with dynamic int8 quantization...")
        converter.convert_to_litert(
            pytorch_model,
            output_path=OUTPUT_DIR,
            output_name_prefix="functiongemma-mobile-actions",
            prefill_seq_len=256,
            kv_cache_max_len=1024,
            quantize="dynamic_int8",
            export_config=export_config,
            tokenizer_model_path=tokenizer_path,
            base_llm_metadata_path=metadata_path,
            output_format="litertlm",
        )
        print("Conversion call completed")

        # Find the output files
        output_files = list(Path(OUTPUT_DIR).glob("*.litertlm")) + list(Path(OUTPUT_DIR).glob("*.tflite")) + list(Path(OUTPUT_DIR).glob("*.bin"))
        if output_files:
            for f in output_files:
                size_mb = f.stat().st_size / (1024 * 1024)
                print(f"Success! Saved: {f.name} ({size_mb:.1f} MB)")
        else:
            print(f"Conversion complete. Check {OUTPUT_DIR} for output files.")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    convert_to_litertlm()
