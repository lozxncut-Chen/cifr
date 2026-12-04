# Frozen benchmark checkpoints

`rte/` and `mrpc/` each contain one frozen Hugging Face BERT-base-uncased classifier and its tokenizer, `training.json`, a 64-row unlabeled prior, and the official labeled GLUE validation split. 

The base model is [Google BERT](https://huggingface.co/google-bert/bert-base-uncased), under the [Apache License 2.0](LICENSE-BERT). Task data comes from the [GLUE distribution](https://huggingface.co/datasets/nyu-mll/glue).
