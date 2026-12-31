"""Write the MNIST comparison report from finished and unfinished seeds."""

from __future__ import annotations

import json
from statistics import fmean, stdev

import numpy as np

# Results name each memory "<key>_w<warm-up epochs>".
LABELS = {
    "fixed": "Fixed memory",
    "dynamic_forward": "Dynamic, forward writes",
    "dynamic_settled": "Dynamic, settled writes",
}


def _row(cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def _table(header, rows):
    return [_row(header), _row(["---"] * len(header)), *map(_row, rows), ""]


def _percent(value):
    return "-" if value is None else f"{100 * value:.2f}%"


def _columns(warmup):
    """Result keys for one warm-up length, starting with no memory."""
    return ["no_memory", *(f"{name}_w{warmup}" for name in LABELS)]


def _warmups(run):
    memories = run["fingerprint"]["memories"].values()
    return sorted({config["warmup_epochs"] for config in memories})


def load_progress(directory, seeds):
    """Read each seed's result, or the history in its last checkpoint."""
    progress = {}
    for seed in seeds:
        result, checkpoint = (directory / f"seed{seed}{s}" for s in (".json", ".npz"))
        if result.is_file():
            record = json.loads(result.read_text(encoding="utf-8"))
        elif checkpoint.is_file():
            with np.load(checkpoint, allow_pickle=False) as saved:
                record = json.loads(str(saved["record"]))
        else:
            record = {"history": []}
        progress[seed] = {**record, "finished": result.is_file()}
    return progress


def _status(progress, check, epochs):
    """List what has finished and what is left."""
    rows, left = [], []
    if check is None:
        left.append("Training check")
    for seed, run in progress.items():
        done = len(run["history"])
        hours = sum(entry["seconds"] for entry in run["history"]) / 3600
        final = "done" if run["finished"] else "not done"
        rows.append([seed, f"{done} of {epochs}", final, f"{hours:.2f}"])
        if done < epochs:
            left.append(f"Seed {seed}: {epochs - done} epochs and the final test")
        elif not run["finished"]:
            left.append(f"Seed {seed}: the final test")
    lines = ["## Status", ""]
    lines += [f"Training check: {'done' if check else 'not done'}.", ""]
    lines += _table(["Seed", "Epochs trained", "Final test", "Hours so far"], rows)
    if left:
        return [*lines, "**Left to do**", "", *(f"- {item}" for item in left), ""]
    return [*lines, "**All runs are finished.**", ""]


def _summary(results, warmups):
    """Mean, spread, and lowest seed, so that one failed seed stays visible."""
    rows = []
    variants = [("-", "No memory", "no_memory")]
    variants += [
        (warmup, label, f"{name}_w{warmup}")
        for warmup in warmups
        for name, label in LABELS.items()
    ]
    for warmup, label, key in variants:
        clean = [run["clean"][key] for run in results]
        validation = [run["history"][-1]["validation"][key] for run in results]
        spread = _percent(stdev(clean)) if len(clean) > 1 else "-"
        rows.append(
            [
                warmup,
                label,
                _percent(fmean(validation)),
                _percent(fmean(clean)),
                spread,
                _percent(min(clean)),
            ]
        )
    header = ["Warm-up epochs", "Memory", "Validation mean", "Test mean"]
    return _table([*header, "Test standard deviation", "Lowest test seed"], rows)


def _results(runs, warmups):
    """Final test tables. Every mean covers the finished seeds only."""
    results = list(runs.values())
    lines = [f"## Summary over seeds {list(runs)}", ""]
    lines += [
        "Every warm-up length that was run is listed. Choose between them by "
        "validation accuracy, not by test accuracy.",
        "",
    ]
    lines += _summary(results, warmups)
    header = ["No memory", *LABELS.values()]
    for warmup in warmups:
        lines += [f"## Clean test accuracy, warm-up {warmup}", ""]
        rows = [
            [seed, *(_percent(run["clean"][name]) for name in _columns(warmup))]
            for seed, run in runs.items()
        ]
        lines += _table(["Seed", *header], rows)

    for warmup in warmups:
        lines += [f"## Accuracy under corruption, warm-up {warmup} (mean)", ""]
        rows = [
            [
                kind,
                level,
                *(
                    _percent(fmean(run["corrupted"][kind][level][n] for run in results))
                    for n in _columns(warmup)
                ),
            ]
            for kind, levels in results[0]["corrupted"].items()
            for level in levels
        ]
        lines += _table(["Corruption", "Level", *header], rows)

    lines += ["## Memory structure at the end of training", ""]
    rows = [
        [seed, warmup, label, *run["memory"][f"{name}_w{warmup}"].values()]
        for seed, run in runs.items()
        for warmup in warmups
        for name, label in LABELS.items()
    ]
    header = ["Seed", "Warm-up epochs", "Memory", "Active", "Splits", "Merges"]
    return lines + _table([*header, "Prunes"], rows)


def _history(progress, warmups):
    lines = ["## Validation by epoch", ""]
    lines += [
        "The shared center is fixed at the end of the warm-up. **Center shift** is "
        "the distance from the forward-write center to the current mean validation "
        "embedding, divided by the mean distance of the embeddings to their mean. "
        "A large shift together with a drop in the memory columns means that the "
        "embeddings moved away from the center.",
        "",
    ]
    header = ["Seed", "Epoch", "Energy", "No memory", *LABELS.values()]
    header += ["Center shift", "Active, forward", "Active, settled"]
    for warmup in warmups:
        rows = []
        for seed, run in progress.items():
            for entry in run["history"]:
                shift = entry["center_shift"][f"dynamic_forward_w{warmup}"]
                rows.append(
                    [
                        seed,
                        entry["epoch"],
                        f"{entry['energy']:.4f}",
                        *(_percent(entry["validation"][n]) for n in _columns(warmup)),
                        "-" if shift is None else f"{shift:.2f}",
                        entry["memory"][f"dynamic_forward_w{warmup}"]["active"],
                        entry["memory"][f"dynamic_settled_w{warmup}"]["active"],
                    ]
                )
        lines += [f"### Warm-up {warmup}", "", *_table(header, rows)]
    return lines


def write_report(directory, seeds, epochs, *, smoke):
    """Report measured values only, and name everything that is missing."""
    progress = load_progress(directory, seeds)
    path = directory / "check.json"
    check = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    started = [run for run in progress.values() if run["history"]]
    finished = {seed: run for seed, run in progress.items() if run["finished"]}
    if any(
        run["fingerprint"]["settings"] != started[0]["fingerprint"]["settings"]
        for run in started
    ):
        raise ValueError("The seeds were run with different settings.")
    warmups = _warmups(started[0]) if started else []
    if any(_warmups(run) != warmups for run in started):
        raise ValueError("The seeds were run with different warm-up lengths.")

    lines = ["# Dynamic Hopfield memory on MNIST", ""]
    if smoke:
        lines += ["**Smoke run on a few images. These are not results.**", ""]
    lines += _status(progress, check, epochs)
    if started:
        settings = json.dumps(started[0]["fingerprint"]["settings"])
        lines += [f"Settings: `{settings}`.", ""]
    for seed, run in finished.items():
        lines += [f"Seed {seed} environment: `{json.dumps(run['environment'])}`.", ""]
    lines += [
        "Each seed trains one predictive-coding network, and all memories observe "
        "that run. Every column therefore uses the same weights. Accuracy comes "
        "from a single forward pass. Fixed memory keeps its 10 slots and still "
        "applies the batch updates.",
        "",
        "**Label use:** the settled-write memory stores latents inferred with the "
        "training label clamped, for the batch writes and the epoch-end pass. Its "
        "prototypes carry label information. The forward-write memories do not "
        "write label-clamped latents.",
        "",
    ]
    if finished:
        lines += _results(finished, warmups)
    else:
        lines += ["No seed has a final test result yet.", ""]
    if started:
        lines += _history(progress, warmups)
    if check:
        lines += ["## Training check", ""]
        lines += _table(["Measure", "Value"], check.items())
    flag = " --smoke" if smoke else ""
    lines += ["## Reproduce", "", "```bash"]
    lines += [
        f"python experiments/hopfield/dynamic/run_mnist.py {command}{flag}"
        for command in ("check", "train", "report")
    ]
    lines += ["```", ""]
    path = directory / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {path}")
