## Table 1: Fine-Tuning Method Comparison (Qwen3-0.6B)

| Method   | BFCL Accuracy | Delta vs Baseline | Train Time |
|----------|---------------|-------------------|------------|
| Baseline |  82.25%       | --                | --         |
| LoRA     |  49.50%       | -32.75pp          | 5min       |
| QLoRA    |  55.50%       | -26.75pp          | 3min       |
| Full SFT |   0.00%       | -82.25pp          | 8min       |

## Table 2: Cost-Accuracy Pareto Frontier

| Model      | BFCL Accuracy | Throughput@32 (tok/s) | Est USD/M tokens |
|------------|---------------|-----------------------|------------------|
| Qwen3-0.6B |  82.25%       |                 3,509 | USD          0.27 |
| Qwen3-1.7B |  89.00%       |                 3,670 | USD          0.26 |
| Qwen3-4B   |  93.75%       |                 2,772 | USD          0.34 |
| Qwen3-8B   |  95.75%       |                 2,246 | USD          0.42 |
