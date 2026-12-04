import numpy as np
import torch


class Samples:
    def __init__(self, rng, attention_seed=None):
        self.rng = rng
        self.attention_rng = (torch.Generator().manual_seed(attention_seed)
                              if attention_seed is not None else None)
        self.gelu_values = []
        self.attention_rows = []
        self.key_masks = []

    def batch(self, attention_mask):
        self.valid = attention_mask.cpu().numpy().astype(bool)
        self.token_rows, self.token_columns = np.nonzero(self.valid)
        self.token_counts = self.valid.sum(axis=1)
        self.token_offsets = np.r_[0, np.cumsum(self.token_counts[:-1])]

    def gelu(self, inputs):
        sample = self.rng.integers(len(self.token_columns), size=1024)
        feature = self.rng.integers(inputs.shape[-1], size=1024)
        values = inputs[self.token_rows[sample], self.token_columns[sample], feature]
        self.gelu_values.append(values.cpu().double().numpy())

    def attention(self, scores):
        batch_size, heads = scores.shape[:2]
        if self.attention_rng is None:
            count = 2
            offset = (self.rng.random((batch_size, count)) * self.token_counts[:, None]).astype(int)
            head = self.rng.integers(heads, size=offset.shape)
        else:
            count = heads
            draws = torch.rand(batch_size, heads, generator=self.attention_rng)
            offset = (draws * torch.from_numpy(self.token_counts)[:, None]).long().numpy()
            offset[:, ::4] = 0  # Include the classifier's CLS query for one in four heads.
            head = np.arange(heads)
        token = self.token_columns[self.token_offsets[:, None] + offset]
        chosen = scores[np.arange(batch_size)[:, None], head, token].flatten(0, 1)
        visible = self.valid.repeat(count, axis=0)
        self.attention_rows.append(np.where(visible, chosen.cpu().double().numpy(), 0.0))
        self.key_masks.append(visible)

    def arrays(self):
        width = max(batch.shape[1] for batch in self.attention_rows)
        rows = np.concatenate([
            np.pad(batch, ((0, 0), (0, width - batch.shape[1]))) for batch in self.attention_rows
        ])
        masks = np.concatenate([
            np.pad(batch, ((0, 0), (0, width - batch.shape[1]))) for batch in self.key_masks
        ])
        return np.concatenate(self.gelu_values), rows, masks
