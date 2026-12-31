"""MNIST splits and corruptions for the dynamic memory comparison.

Split sizes, corruption rules, and noise levels follow Experiment 4. The random
draws come from NumPy, so individual images differ from the PyTorch reference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "capacity"))
from data_loader import DATASETS, Dataset, _read_split, ensure_dataset  # noqa: E402

# Registered here only, so the capacity experiment keeps its own dataset list.
DATASETS["mnist"] = Dataset(
    mirrors=(
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
    ),
    files={
        "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
        "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    },
)
CORRUPTIONS = {
    "gaussian": (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
    "salt_pepper": (0.0, 0.05, 0.1, 0.2, 0.3, 0.4),
    "occlusion": (0, 7, 10, 14),
}


def load_mnist():
    """Return the official train and test sets with pixels in [0, 1]."""
    directory = ensure_dataset("mnist")
    sets = []
    for prefix, count in (("train", 60_000), ("t10k", 10_000)):
        images, labels = _read_split(directory, prefix, count, (28, 28))
        images = images.reshape(-1, 28, 28, 1).astype(np.float32) / np.float32(255)
        sets.append((images, labels.astype(np.int32)))
    return tuple(sets)


def split_mnist(sets, seed, *, train, validation, test):
    """Draw the seed's validation and training images. Test keeps its order."""
    (images, labels), (test_images, test_labels) = sets
    order = np.random.default_rng([seed, 0]).permutation(len(labels))
    held_out, rest = order[:validation], order[validation : validation + train]
    return {
        "train": (images[rest], labels[rest]),
        "validation": (images[held_out], labels[held_out]),
        "test": (test_images[:test], test_labels[:test]),
    }


def normalize(images):
    return (images - np.float32(0.1307)) / np.float32(0.3081)


def corrupt(images, kind, level, seed):
    """Corrupt raw pixels in [0, 1] with a draw fixed by seed, kind, and level."""
    stream = [seed, 1, list(CORRUPTIONS).index(kind), round(1000 * level)]
    rng = np.random.default_rng(stream)
    if level == 0:
        return images.copy()
    if kind == "gaussian":
        noise = rng.standard_normal(images.shape, dtype=np.float32)
        return np.clip(images + np.float32(level) * noise, 0, 1)
    if kind == "salt_pepper":
        hit = rng.random(images.shape) < level
        salt = rng.random(images.shape) < 0.5
        return np.where(hit, salt.astype(np.float32), images)
    corrupted = images.copy()
    corners = rng.integers(0, images.shape[1] - level + 1, size=(len(images), 2))
    for image, (top, left) in zip(corrupted, corners, strict=True):
        image[top : top + level, left : left + level] = 0
    return corrupted
