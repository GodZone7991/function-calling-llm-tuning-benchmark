# Loose vs Strict Name Matching — BFCL v4 simple_python (400 samples)

Loose mode: after exact name match fails, fall back to substring match
(gt_name in call_name OR call_name in gt_name), but still require all
parameter checks to pass.

| Model | Strict % | Loose % | Delta (pp) | Correct/400 (strict) | Correct/400 (loose) |
|-------|----------|---------|------------|---------------------|---------------------|
| Qwen-2.5-7B-Instruct (baseline) | 92.8% | 92.8% | +0.0 | 371 | 371 |
| Qwen-2.5-3B-Instruct (baseline) | 91.0% | 91.2% | +0.2 | 364 | 365 |
| Qwen-2.5-7B + LoRA r32 (fine-tuned) | 42.5% | 50.5% | **+8.0** | 170 | 202 |

## Key Findings

- **Baselines unaffected**: loose matching adds 0-1 samples. Baselines already emit exact function names.
- **Fine-tuned model recovers 32 samples (+8.0pp)** via loose matching. These are the module-prefix mismatches (e.g., model outputs `area_triangle` where GT expects `geometry.area_triangle`).
- **Revised regression decomposition**: of the 50.3pp gap between 7B baseline (92.8%) and fine-tuned strict (42.5%):
  - ~8pp is module-prefix mismatch (recovered by loose matching)
  - ~42pp is genuine behavioral regression (missing params + refusals)
- The 50.5% loose score is lower than the earlier estimate of 55-58% in RESULTS.md. The estimate assumed more prefix mismatches; the actual data shows fewer prefix issues and more parameter/refusal failures.
