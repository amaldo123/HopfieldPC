"""Compare no memory, fixed memory, and Dynamic memory on MNIST.

Each seed trains one PC network. All memory variants observe that same run.

    python experiments/hopfield/dynamic/run_mnist.py check
    python experiments/hopfield/dynamic/run_mnist.py train
    python experiments/hopfield/dynamic/run_mnist.py report

``train`` saves a checkpoint after every epoch and continues from it when the
command runs again. Add ``--smoke`` to exercise every step on a few images.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fabricpc import setup_jax
from fabricpc.core.activations import ReLUActivation, SoftmaxActivation
from fabricpc.core.energy import CrossEntropyEnergy
from fabricpc.core.inference import InferenceSGD
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.hopfield import HopfieldDynamicConfig, initialize_hopfield_dynamic
from fabricpc.nodes import (
    ConvNode,
    IdentityNode,
    Linear,
    MaxPool,
    insert_hopfield_read,
)
from fabricpc.training import train

from mnist_data import CORRUPTIONS, corrupt, load_mnist, normalize, split_mnist
from mnist_report import write_report

WIDTH = 64
EVAL_BATCH = 250
SEEDS = (0, 1, 2, 3, 4)
# Epochs before the shared center is fixed. Experiment 4 uses 1.
WARMUPS = (1, 2, 3)


@dataclass(frozen=True)
class Settings:
    """Experiment 4's training budget with the approved PC solver."""

    epochs: int = 10
    batch_size: int = 128
    learning_rate: float = 0.001
    eta_infer: float = 0.05
    infer_steps: int = 20
    train: int = 55_000
    validation: int = 5_000
    test: int = 10_000


SMOKE = Settings(epochs=4, batch_size=32, train=160, validation=64, test=100)


class Batches:
    """Batches in the given order, built one at a time."""

    def __init__(self, images, labels, order, size):
        self.images, self.labels = images, labels
        self.order, self.size = order, size

    def __len__(self):
        return math.ceil(len(self.order) / self.size)

    def __iter__(self):
        for start in range(0, len(self.order), self.size):
            rows = self.order[start : start + self.size]
            yield {"x": normalize(self.images[rows]), "y": self.labels[rows]}


def build_graph(settings):
    """Experiment 4's encoder and linear head as a PC graph."""
    nodes = [
        IdentityNode(shape=(28, 28, 1), name="pixels"),
        ConvNode(shape=(28, 28, 32), kernel_size=(3, 3), name="conv1"),
        MaxPool(shape=(14, 14, 32), window_shape=(2, 2), name="pool1"),
        ConvNode(shape=(14, 14, 64), kernel_size=(3, 3), name="conv2"),
        MaxPool(shape=(7, 7, 64), window_shape=(2, 2), name="pool2"),
        Linear(
            shape=(128,), name="fc1", activation=ReLUActivation(), flatten_input=True
        ),
        Linear(shape=(WIDTH,), name="embedding"),
        Linear(
            shape=(10,),
            name="class",
            activation=SoftmaxActivation(),
            energy=CrossEntropyEnergy(),
        ),
    ]
    return graph(
        nodes=nodes,
        edges=[Edge(source=a, target=b) for a, b in zip(nodes, nodes[1:])],
        task_map=TaskMap(x=nodes[0], y=nodes[-1]),
        inference=InferenceSGD(settings.eta_infer, settings.infer_steps),
    )


def memory_configs(seed):
    """The fixed-capacity control and both write sources, for each warm-up."""
    variants = {
        "fixed": {"adapt_structure": False},
        "dynamic_forward": {},
        "dynamic_settled": {"write_source": "settled"},
    }
    return {
        f"{name}_w{warmup}": HopfieldDynamicConfig(
            node_name="embedding", seed=seed, warmup_epochs=warmup, **options
        )
        for warmup in WARMUPS
        for name, options in variants.items()
    }


def center_shifts(structure):
    """Return a function that measures how far each fixed center is off.

    The value is the distance from the bank's center to the current mean
    embedding, divided by the mean distance of the embeddings to their mean.
    """

    @jax.jit
    def encode(params, images):
        state = initialize_graph_state(
            structure,
            images.shape[0],
            jax.random.PRNGKey(0),
            {"pixels": images},
            params=params,
        )
        return state.nodes["embedding"].z_latent

    def measure(params, banks, images):
        latents = np.concatenate(
            [
                np.asarray(
                    encode(params, normalize(images[start : start + EVAL_BATCH]))
                )
                for start in range(0, len(images), EVAL_BATCH)
            ]
        )
        mean = latents.mean(axis=0)
        spread = np.linalg.norm(latents - mean, axis=1).mean()
        return {
            name: (
                float(np.linalg.norm(np.asarray(bank.center) - mean) / spread)
                if bool(bank.ready)
                else None
            )
            for name, bank in banks.items()
        }

    return measure


class Evaluator:
    """Single forward pass accuracy without memory and through each bank."""

    def __init__(self, structure, configs):
        self._plain, self._read = self._counter(structure, None), None
        if configs:
            # The banks differ only in how they are written, so they share a read.
            self._read = self._counter(structure, next(iter(configs.values())))

    @staticmethod
    def _counter(structure, config):
        @jax.jit
        def count(params, bank, images, labels):
            graph_, buffers = structure, None
            if config is not None:
                graph_, params = insert_hopfield_read(structure, params, config)
                buffers = {"hopfield_read": bank.node_buffers()}
            state = initialize_graph_state(
                graph_,
                images.shape[0],
                jax.random.PRNGKey(0),
                {"pixels": images},
                params=params,
                node_buffers=buffers,
            )
            return jnp.sum(state.nodes["class"].z_mu.argmax(-1) == labels)

        return count

    def __call__(self, params, banks, images, labels):
        """Return each variant's accuracy on raw images in [0, 1].

        A bank that is still in its warm-up has no prototypes and scores None.
        """
        ready = {name: bank for name, bank in banks.items() if bool(bank.ready)}
        correct = dict.fromkeys(["no_memory", *ready], 0)
        for start in range(0, len(labels), EVAL_BATCH):
            rows = slice(start, start + EVAL_BATCH)
            batch = jnp.asarray(normalize(images[rows]))
            correct["no_memory"] += int(self._plain(params, None, batch, labels[rows]))
            for name, bank in ready.items():
                correct[name] += int(self._read(params, bank, batch, labels[rows]))
        return {
            name: correct[name] / len(labels) if name in correct else None
            for name in ["no_memory", *banks]
        }


class EpochBatches:
    """Shuffled batches whose order depends only on the seed and the epoch."""

    def __init__(self, images, labels, size, seed, epoch):
        self.data, self.size = (images, labels), size
        self.seed, self.epoch = seed, epoch

    def __len__(self):
        return math.ceil(len(self.data[1]) / self.size)

    def __iter__(self):
        rng = np.random.default_rng([self.seed, 2, self.epoch])
        self.epoch += 1
        return iter(Batches(*self.data, rng.permutation(len(self.data[1])), self.size))


def initial_run(settings, seed, configs):
    """Return the graph, the optimizer, and the state at epoch zero."""
    structure = build_graph(settings)
    optimizer = optax.adam(settings.learning_rate)
    params = initialize_params(structure, jax.random.PRNGKey(seed))
    banks = {n: initialize_hopfield_dynamic(c, WIDTH) for n, c in configs.items()}
    return structure, optimizer, (params, optimizer.init(params), banks)


def fit(structure, optimizer, state, settings, seed, data, configs, start, **options):
    """Train from epoch ``start`` to the end with every bank attached."""
    params, opt_state, banks = state
    images, labels = data
    if configs:
        options.update(
            hopfield_dynamic=configs,
            hopfield_dynamic_state=banks,
            hopfield_dynamic_loader=Batches(
                images, labels, np.arange(len(labels)), settings.batch_size
            ),
        )
    return train(
        params,
        structure,
        EpochBatches(images, labels, settings.batch_size, seed, start),
        optimizer,
        {"num_epochs": settings.epochs - start, "total_epochs": settings.epochs},
        jax.random.fold_in(jax.random.PRNGKey(seed), 1),
        opt_state=opt_state,
        start_epoch=start,
        verbose=False,
        **options,
    )


def fingerprint(settings, seed, configs):
    """Settings a checkpoint must share with the run that continues it."""
    return {
        "settings": asdict(settings),
        "seed": seed,
        "memories": {name: asdict(config) for name, config in configs.items()},
    }


def save_checkpoint(path, state, record):
    """Write one file atomically, so an interrupted save cannot corrupt it."""
    leaves = jax.device_get(jax.tree_util.tree_leaves(state))
    arrays = {f"leaf_{index}": leaf for index, leaf in enumerate(leaves)}
    stage = path.with_suffix(".tmp")
    with stage.open("wb") as stream:
        np.savez(stream, record=np.array(json.dumps(record)), **arrays)
    os.replace(stage, path)


def load_checkpoint(path, template, expected):
    leaves, tree = jax.tree_util.tree_flatten(template)
    with np.load(path, allow_pickle=False) as saved:
        record = json.loads(str(saved["record"]))
        if record["fingerprint"] != json.loads(json.dumps(expected)):
            raise ValueError(f"{path} belongs to a run with different settings.")
        restored = [jnp.asarray(saved[f"leaf_{i}"]) for i in range(len(leaves))]
    for new, old in zip(restored, leaves, strict=True):
        if new.shape != old.shape or new.dtype != old.dtype:
            raise ValueError(f"{path} does not match the current state layout.")
    return jax.tree_util.tree_unflatten(tree, restored), record


class OutOfTime(Exception):
    """The session budget cannot fit another epoch."""


def structure_counts(banks):
    return {
        name: {
            "active": int(bank.active_mask.sum()),
            "splits": int(bank.split_count),
            "merges": int(bank.merge_count),
            "prunes": int(bank.prune_count),
        }
        for name, bank in banks.items()
    }


def run_seed(settings, seed, sets, directory, deadline):
    """Train one seed, or continue it, and score the finished network."""
    result_path = directory / f"seed{seed}.json"
    configs = memory_configs(seed)
    marker = json.loads(json.dumps(fingerprint(settings, seed, configs)))
    if result_path.is_file():
        if json.loads(result_path.read_text())["fingerprint"] != marker:
            raise ValueError(f"{result_path} belongs to a run with other settings.")
        print(f"seed {seed}: already finished", flush=True)
        return
    data = split_mnist(
        sets,
        seed,
        train=settings.train,
        validation=settings.validation,
        test=settings.test,
    )
    structure, optimizer, state = initial_run(settings, seed, configs)
    path, history = directory / f"seed{seed}.npz", []
    if path.is_file():
        state, record = load_checkpoint(path, state, marker)
        history = record["history"]
        print(f"seed {seed}: continuing after epoch {len(history)}", flush=True)
    evaluate, measure_shift = Evaluator(structure, configs), center_shifts(structure)
    clock = [time.perf_counter()]

    def on_epoch(ctx):
        banks = ctx.hopfield_dynamic_state
        if not math.isfinite(ctx.metrics["energy"]):
            raise FloatingPointError(f"Nonfinite energy in epoch {ctx.epoch_idx + 1}.")
        entry = {
            "epoch": ctx.epoch_idx + 1,
            "energy": ctx.metrics["energy"],
            "validation": evaluate(ctx.params, banks, *data["validation"]),
            "memory": structure_counts(banks),
            "center_shift": measure_shift(ctx.params, banks, data["validation"][0]),
        }
        entry["seconds"] = time.perf_counter() - clock[0]
        clock[0] = time.perf_counter()
        history.append(entry)
        record = {"fingerprint": marker, "history": history}
        save_checkpoint(path, (ctx.params, ctx.opt_state, banks), record)
        print(f"seed {seed}: {json.dumps(entry)}", flush=True)
        # Leave room for the longest epoch so far and the final evaluation.
        needed = 1.2 * max(item["seconds"] for item in history)
        if len(history) < settings.epochs and time.perf_counter() + needed > deadline:
            raise OutOfTime

    if len(history) < settings.epochs:
        result = fit(
            structure,
            optimizer,
            state,
            settings,
            seed,
            data["train"],
            configs,
            len(history),
            epoch_callback=on_epoch,
        )
        state = (result.params, result.opt_state, result.hopfield_dynamic_state)
    params, _, banks = state
    images, labels = data["test"]
    scores = {
        kind: {
            str(level): evaluate(
                params, banks, corrupt(images, kind, level, seed), labels
            )
            for level in levels
        }
        for kind, levels in CORRUPTIONS.items()
    }
    result = {
        "fingerprint": marker,
        "clean": evaluate(params, banks, images, labels),
        "corrupted": scores,
        "memory": structure_counts(banks),
        "history": history,
        "environment": {
            "jax": jax.__version__,
            "device": jax.devices()[0].device_kind,
            "python": platform.python_version(),
        },
    }
    stage = result_path.with_suffix(".json.tmp")
    stage.write_text(json.dumps(result, indent=1), encoding="utf-8")
    os.replace(stage, result_path)
    print(f"seed {seed}: clean test accuracy {result['clean']}", flush=True)


def check(settings, sets, directory, *, steps):
    """Measure the solver's speed, then compare weights with and without banks."""
    size = settings.batch_size
    short = replace(settings, epochs=1, train=steps * size)
    data = split_mnist(sets, 0, train=short.train, validation=1000, test=10)
    structure, optimizer, state = initial_run(short, 0, {})
    ticks = [time.perf_counter()]
    result = fit(
        structure,
        optimizer,
        state,
        short,
        0,
        data["train"],
        {},
        0,
        iter_callback=lambda ctx: ticks.append(time.perf_counter()),
    )
    durations = np.diff(ticks)
    accuracy = Evaluator(structure, {})(result.params, {}, *data["validation"])
    step_s = float(np.median(durations[1:]))
    full_steps = settings.epochs * math.ceil(settings.train / size)

    # Two epochs after the longest warm-up cover batch writes and structure changes.
    small = replace(settings, epochs=max(WARMUPS) + 2, train=10 * size)
    images, labels = data["train"]
    subset = (images[: small.train], labels[: small.train])
    weights = []
    for configs in ({}, memory_configs(0)):
        parts = initial_run(small, 0, configs)
        run = fit(*parts, small, 0, subset, configs, 0)
        weights.append(jax.device_get(jax.tree_util.tree_leaves(run.params)))
    same = all(np.array_equal(a, b) for a, b in zip(*weights, strict=True))
    gap = max(float(np.abs(a - b).max()) for a, b in zip(*weights, strict=True))
    report = {
        "device": jax.devices()[0].device_kind,
        "steps": steps,
        "validation_accuracy": accuracy["no_memory"],
        "first_step_seconds": float(durations[0]),
        "median_step_seconds": step_s,
        "training_steps_only_hours_per_seed": full_steps * step_s / 3600,
        "weights_identical_with_memories": same,
        "largest_weight_difference": gap,
    }
    (directory / "check.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    if not same:
        raise RuntimeError("Attaching the memories changed the trained weights.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=("check", "train", "report"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--hours", type=float, default=math.inf, help="Stop cleanly within this time."
    )
    args = parser.parse_args()
    deadline = time.perf_counter() + 3600 * args.hours
    settings = SMOKE if args.smoke else Settings()
    name = "mnist_smoke" if args.smoke else "mnist"
    directory = args.output or Path("outputs/hopfield_dynamic") / name
    directory.mkdir(parents=True, exist_ok=True)
    if args.command == "report":
        write_report(directory, args.seeds, settings.epochs, smoke=args.smoke)
        return
    setup_jax()
    sets = load_mnist()
    if args.command == "check":
        check(settings, sets, directory, steps=5 if args.smoke else 100)
        return
    for seed in args.seeds:
        try:
            run_seed(settings, seed, sets, directory, deadline)
        except OutOfTime:
            print("Time budget reached. Run the same command again to continue.")
            return


if __name__ == "__main__":
    main()
