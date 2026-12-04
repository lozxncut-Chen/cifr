from contextlib import ExitStack

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from base import activation, numerator
from calibration.fourier import residual
from calibration.sample import Samples


class Observer(TorchFunctionMode):

    def __init__(self, callback):
        self.callback = callback
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.softmax and args[0].ndim == 4 and kwargs.get("dim") == -1:
            self.calls += 1
            replacement = self.callback(args[0])
            if replacement is not None:
                return replacement
        return func(*args, **kwargs)


class Bert:
    def __init__(self, checkpoint, device, max_length, batch_size):
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model, loading = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, attn_implementation="eager", local_files_only=True,
            dtype=torch.float32, output_loading_info=True,
        )
        if loading["missing_keys"] or loading["mismatched_keys"]:
            raise ValueError("Checkpoint must contain all classifier and encoder weights")
        self.model = model.to(device).eval().requires_grad_(False)
        if (model.config.model_type != "bert" or model.config.is_decoder
                or model.config.num_labels < 2 or model.config.hidden_act != "gelu"):
            raise ValueError("Use an encoder BERT classification checkpoint with exact GELU and at least two labels")
        if max_length > self.model.config.max_position_embeddings:
            raise ValueError("Sequence length exceeds the checkpoint's position embeddings")
        self.layers = self.model.bert.encoder.layer
        self.device, self.max_length, self.batch_size = device, max_length, batch_size

    def forward(self, examples, gelu="exact", attention="exact", gfit=None, afit=None,
                rng=None, *, coefficient_grad=False, attention_seed=None):
        context = torch.enable_grad if coefficient_grad else torch.inference_mode
        with context():
            return self.infer(examples, gelu, attention, gfit, afit, rng, attention_seed)

    def infer(self, examples, gelu, attention, gfit, afit, rng, attention_seed=None):
        logits = []
        samples = Samples(rng, attention_seed) if rng is not None else None
        counters = torch.zeros(5, dtype=torch.int64, device=self.device)

        def activate(_, args, output):
            x = args[0]
            if samples is not None:
                samples.gelu(x)
            if gelu != "exact":
                base = activation(x, gelu)
                return base if gfit is None else base + residual(x, gfit)
            return None

        def normalize(scores):
            key_mask = mask[:, None, None, :]
            if samples is not None:
                samples.attention(scores)
            if attention == "exact":
                return None
            x = torch.where(key_mask, scores, 0.0)
            q = numerator(x, attention)
            if afit is not None:
                q = q + residual(x, afit)
            q = torch.where(key_mask, q, 0.0)
            z = q.sum(dim=-1, keepdim=True)
            query_mask = mask[:, None, :]
            valid = query_mask[..., None] & key_mask
            counters[0] += ((q < 0).any(dim=-1) & query_mask).sum()
            counters[1] += ((z.squeeze(-1) <= 0) & query_mask).sum()
            counters[2] += (query_mask.sum() * scores.shape[1])
            counters[3] += ((q == 0) & valid).sum()
            counters[4] += ((z.squeeze(-1) == 0) & query_mask).sum()
            if attention == "2quad" and afit is None:
                return q / (z + 1e-8)
            if attention in ("2relu", "custom") and afit is None:
                return (q + key_mask * (1e-12 / key_mask.sum(dim=-1, keepdim=True))) / (z + 1e-12)
            return q / z

        with ExitStack() as stack:
            if gelu != "exact" or samples is not None:
                for layer in self.layers:
                    hook = layer.intermediate.intermediate_act_fn.register_forward_hook(activate)
                    stack.callback(hook.remove)

            for start in range(0, len(examples), self.batch_size):
                rows = examples[start:start + self.batch_size]
                second = [row["sentence2"] for row in rows] if "sentence2" in rows[0] else None
                batch = self.tokenizer(
                    [row["sentence1"] for row in rows], second, padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                )
                if samples is not None:
                    samples.batch(batch.attention_mask)
                batch = batch.to(self.device)
                mask = batch.attention_mask.bool()
                if samples is not None or attention != "exact":
                    observer = Observer(normalize)
                    with observer:
                        output = self.model(**batch)
                    if observer.calls != len(self.layers):
                        raise RuntimeError(f"Hooked {observer.calls} attention layers, expected {len(self.layers)}")
                else:
                    output = self.model(**batch)
                logits.append(output.logits.cpu())

        logits = torch.cat(logits)
        if not logits.isfinite().all():
            raise RuntimeError(f"Nonfinite logits: {gelu}/{attention}, attention counts={counters.tolist()}")
        stats = dict(zip(("negative_attention_rows", "nonpositive_denominator_rows", "attention_rows",
                          "zero_valid_numerators", "zero_denominator_rows"), counters.tolist()))
        if samples is None:
            return logits, stats
        return logits, *samples.arrays()
