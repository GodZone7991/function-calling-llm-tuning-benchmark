"""
Quantize the best model to FP8 for H100-optimized inference.
Uses llmcompressor for static FP8 quantization.
"""
import argparse
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier


def quantize(model_path, output_path):
    oneshot(
        model=model_path,
        recipe=QuantizationModifier(
            targets="Linear",
            scheme="FP8_DYNAMIC",
            ignore=["lm_head"],  # Keep output layer in full precision
        ),
        output_dir=output_path,
    )
    print(f"FP8 model saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="./outputs/qwen-lora-r32/merged")
    parser.add_argument("--output-path", default="./outputs/qwen-lora-r32-fp8")
    args = parser.parse_args()
    quantize(args.model_path, args.output_path)
