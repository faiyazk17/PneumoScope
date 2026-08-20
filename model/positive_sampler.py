import torch
from torch.utils.data import Sampler
import random


class PositiveOversampleSampler(Sampler):
    def __init__(self, labels, num_samples, positive_ratio=0.5):
        self.labels = labels
        self.num_samples = num_samples
        self.positive_ratio = positive_ratio

        self.pos_indices = [i for i, label in enumerate(labels) if label == 1]
        self.neg_indices = [i for i, label in enumerate(labels) if label == 0]

        if not self.pos_indices or not self.neg_indices:
            raise ValueError(
                "Need both positive and negative samples for oversampling."
            )

    def __iter__(self):
        num_pos = int(self.num_samples * self.positive_ratio)
        num_neg = self.num_samples - num_pos

        pos_sampled = random.choices(self.pos_indices, k=num_pos)
        neg_sampled = random.choices(self.neg_indices, k=num_neg)

        sampled_indices = pos_sampled + neg_sampled
        random.shuffle(sampled_indices)
        return iter(sampled_indices)

    def __len__(self):
        return self.num_samples
