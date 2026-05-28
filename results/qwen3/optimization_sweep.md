# Qwen3-1.7B Inference Optimization Sweep

SGLang 0.5.10.post1, 1xH100 80GB, 200 requests per concurrency level, BFCL function-calling prompts.

Note: --context-length 4096 crashes SGLang with Qwen3-1.7B (CUDA illegal memory access during graph compilation). All configs use 8192.

| Config | Quant | Extras | Thru@32 (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | TPOT p50 (ms) | Lat p99 (ms) | Max C <200ms |
|--------|-------|--------|-----------------|---------------|---------------|---------------|--------------|--------------|
| A_baseline | BF16 | -- | 3533.0 | 72.5 | 129.1 | 4.8 | 292.0 | 32 |
| B_compile | BF16 | torch.compile | 3424.7 | 81.3 | 129.6 | 4.6 | 298.0 | 32 |
| C_fp8 | FP8 | -- | 3670.3 | 71.3 | 119.8 | 4.6 | 263.4 | 32 |
| D_fp8_kvfp8 | FP8 | KV cache FP8 | 3456.3 | 72.9 | 126.4 | 5.0 | 286.6 | 32 |
| E_chunked | best | chunked_prefill=2048 | 3497.2 | 72.7 | 132.5 | 5.2 | 248.0 | 32 |

**Best config:** C_fp8 at 3670.3 tok/s @ concurrency 32
**Improvement over baseline:** +3.9%
**Estimated cost:** $0.26 per 1M output tokens (H100 @ $3.40/hr)
