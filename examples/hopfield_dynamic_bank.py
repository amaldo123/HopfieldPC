"""Attach a dynamic Hopfield bank to a PC run, checkpoint it, and resume on CPU.

Run ``python examples/hopfield_dynamic_bank.py`` from the repository root. Pass
``--write-source settled`` to write the latents after inference instead of the
forward output. The resumed run must match an uninterrupted one. The bank is
then read between the encoder and the head at test time.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp

from fabricpc import setup_jax
from fabricpc.core.activations import SoftmaxActivation, TanhActivation
from fabricpc.core.energy import CrossEntropyEnergy
from fabricpc.core.inference import InferenceSGD
from fabricpc.core.topology import Edge
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_params
from fabricpc.hopfield import HopfieldDynamicConfig, initialize_hopfield_dynamic
from fabricpc.nodes import IdentityNode, Linear, insert_hopfield_read
from fabricpc.training import evaluate, train
from hopfield_fixed_bank import assert_same_tree

EPOCHS, RESUME_AT, CLASSES, WIDTH = 5, 2, 4, 8


def make_graph():
    x = IdentityNode(shape=(6,), name="x")
    embedding = Linear(shape=(WIDTH,), name="embedding", activation=TanhActivation())
    y = Linear(
        shape=(CLASSES,),
        name="class",
        activation=SoftmaxActivation(),
        energy=CrossEntropyEnergy(),
    )
    return graph(
        nodes=[x, embedding, y],
        edges=[Edge(source=x, target=embedding), Edge(source=embedding, target=y)],
        task_map=TaskMap(x=x, y=y),
        inference=InferenceSGD(eta_infer=0.05, infer_steps=20),
    )


def make_batches(seed, samples=256, size=32):
    rng = np.random.default_rng(seed)
    labels = np.arange(samples) % CLASSES
    inputs = 2.0 * np.eye(CLASSES, 6)[labels] + 0.6 * rng.normal(size=(samples, 6))
    return [
        {
            "x": jnp.asarray(inputs[start : start + size], jnp.float32),
            "y": jax.nn.one_hot(labels[start : start + size], CLASSES),
        }
        for start in range(0, samples, size)
    ]


def run_example(directory: Path, *, write_source="forward"):
    """Return test accuracy without and with the bank, and the final bank."""
    structure, optimizer = make_graph(), optax.adam(0.01)
    batches, test_batches = make_batches(0), make_batches(1)
    config = HopfieldDynamicConfig(
        node_name="embedding",
        write_source=write_source,
        max_memories=12,
        initial_memories=3,
    )
    empty = initialize_hopfield_dynamic(config, WIDTH)
    params_key, train_key = jax.random.split(jax.random.PRNGKey(0))
    params = initialize_params(structure, params_key)

    def fit(params, bank, epochs, **options):
        return train(
            params,
            structure,
            batches,
            optimizer,
            {"num_epochs": epochs, "total_epochs": EPOCHS},
            train_key,
            verbose=False,
            hopfield_dynamic={"bank": config},
            hopfield_dynamic_state={"bank": bank},
            # These batches keep their order, so the epoch-end pass can use them.
            hopfield_dynamic_loader=batches,
            **options,
        )

    first = fit(params, empty, RESUME_AT)
    checkpoint = {
        "params": first.params,
        "opt_state": first.opt_state,
        "bank": first.hopfield_dynamic_state["bank"],
        "bank_config": asdict(config),
        "next_epoch": RESUME_AT,
    }
    path = directory.resolve()
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(path, checkpoint)
        restored = checkpointer.restore(
            path,
            item=checkpoint,
            restore_args=ocp.checkpoint_utils.construct_restore_args(checkpoint),
        )
    assert HopfieldDynamicConfig(**restored["bank_config"]) == config
    resumed = fit(
        restored["params"],
        restored["bank"],
        EPOCHS - restored["next_epoch"],
        opt_state=restored["opt_state"],
        start_epoch=restored["next_epoch"],
    )
    whole = fit(params, empty, EPOCHS)
    for field in ("params", "opt_state", "hopfield_dynamic_state"):
        assert_same_tree(getattr(resumed, field), getattr(whole, field))

    bank = resumed.hopfield_dynamic_state["bank"]
    read_structure, read_params = insert_hopfield_read(
        structure, resumed.params, config
    )

    def accuracy(params, structure, **options):
        # algorithm="backprop" evaluates with a single forward pass.
        return evaluate(
            params,
            structure,
            test_batches,
            {},
            train_key,
            algorithm="backprop",
            **options,
        )["accuracy"]

    buffers = {"hopfield_read": bank.node_buffers()}
    return (
        accuracy(resumed.params, structure),
        accuracy(read_params, read_structure, node_buffers=buffers),
        bank,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-source", choices=("forward", "settled"), default="forward"
    )
    args = parser.parse_args()
    setup_jax(platform="cpu")
    with TemporaryDirectory(prefix="hopfield-dynamic-") as scratch:
        direct, read, bank = run_example(
            Path(scratch) / "checkpoint", write_source=args.write_source
        )
    print("The resumed run matches the uninterrupted run.")
    print(f"Test accuracy {direct:.4f} without memory, {read:.4f} with memory")
    print(
        f"Active {int(bank.active_mask.sum())}, splits {int(bank.split_count)}, "
        f"merges {int(bank.merge_count)}, prunes {int(bank.prune_count)}"
    )


if __name__ == "__main__":
    main()
