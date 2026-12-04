# Frozen benchmark checkpoints

`rte/` and `mrpc/` each contain one frozen Hugging Face BERT-base-uncased classifier and its tokenizer, `training.json`, a 64-row unlabeled prior, and the official labeled GLUE validation split. The 64 rows were reserved before task fine-tuning. The benchmark uses the first 40 for fitting and the remaining 24 for selection. RTE reports accuracy on 277 examples and MRPC reports positive-class F1 on 408 examples.

The benchmark pins the original fine-tuned weights using the following SHA-256 values.

| File | SHA-256 |
| --- | --- |
| `rte/model.safetensors` | `ddf0e12028548afd3e4a5ca3bb1b2592bd96e99c3132c0a6b6964167bf9945ab` |
| `mrpc/model.safetensors` | `7ec5b97737f2880046a91bc6b11e12a6a61c798aa4ff3472d73ed6129b85de6d` |
| `rte/prior.jsonl` | `a4a3c48cdcfb68f79673dddc30bb1074bda97a2902742e993d435da4096840f5` |
| `mrpc/prior.jsonl` | `8c7d377ae38babf01df26488b3072aade71f3139d81d3068a65e5aa3069e2a0d` |
| `rte/validation.parquet` | `fb2aa2e04f551133ba663617a15ae133dc22b0f6a969bc0629b5ea6003ee9cf8` |
| `mrpc/validation.parquet` | `33c007dbf5bfa8463d87a13e6226df8c0fcf2596c2cd39d0f3bb79754e00f50f` |

Both weights are bundled locally and total about 835 MiB. If moving the project, include the two weight files alongside the tokenizer and task metadata.

The base model is [Google BERT](https://huggingface.co/google-bert/bert-base-uncased), under the [Apache License 2.0](LICENSE-BERT). Task data comes from the [GLUE distribution](https://huggingface.co/datasets/nyu-mll/glue).
