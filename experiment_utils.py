"""Shared protocol and differentiable MANTIS feature extraction."""
import numpy as np
import torch
from sklearn.model_selection import train_test_split

PROTOCOL = "stratified-validation-v2"


def split_training_indices(labels, validation_size=.2, seed=0):
    """Split only the official training examples; never pass test labels here."""
    indices = np.arange(len(labels))
    return train_test_split(indices, test_size=validation_size, random_state=seed, stratify=labels)


def mantis_embeddings(network, x):
    """(B,C,T) -> (B,C*D), matching MantisTrainer's channel order.

    Unlike trainer.transform(), preserve autograd and the caller's train/eval mode.
    """
    if x.ndim != 3 or x.shape[1] < 1:
        raise ValueError("Expected nonempty channels in a (batch, channel, time) tensor")
    return torch.cat([network(x[:, c:c+1, :]) for c in range(x.shape[1])], dim=1)


@torch.no_grad()
def predict_mantis_embeddings(network, x, device, batch_size=32):
    network.eval()
    return torch.cat([mantis_embeddings(network, batch.to(device)).cpu()
                      for batch in torch.as_tensor(x, dtype=torch.float32).split(batch_size)])
