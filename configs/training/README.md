# Training profile configuration

These profiles are templates for the implemented Stage 4/5 training CLI. They are intentionally invalid for real data until `dataset.manifest` is replaced with a versioned artifact produced by the data and dataset stages.

| Profile | Hardware | Precision | Initial TabFM context cap | Intended use |
| --- | --- | --- | ---: | --- |
| [rtx4050.yaml](rtx4050.yaml) | Local RTX 4050 Laptop GPU, ~6 GiB | FP16 | 1,024 rows | smoke runs and small folds |
| [h100.yaml](h100.yaml) | H100 with at least 40 GiB | BF16 | 16,384 rows | large context tests / high-throughput research |

The context cap is an engineering limit, not a tuned performance parameter. Treat it as a validation-selected, logged TabFM variant. Do not compare models using different row histories without reporting the difference.
