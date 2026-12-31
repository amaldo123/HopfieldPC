"""Save Experiment 4 reference values for the dynamic Hopfield bank tests.

This is the only file that imports the PyTorch reference. The package and the
tests read the saved JSON. Run it in an environment that has PyTorch, against
a clean checkout of ``hopfieldpc-memory-core``:

    python scripts/export_hopfield_dynamic_reference.py --reference PATH
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "reference"
    / "hopfield_dynamic.json"
)


def _git(reference: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(reference), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def threshold_cases() -> list[dict]:
    """Resolve every automatic threshold through the reference bank."""
    from hopfieldpc import GlobalDynamicConfig, GlobalDynamicHopfieldBank
    from hopfieldpc.functional import auto_split_scale

    cases = []
    for dim, active, samples, scale, accuracy in (
        (64, 10, 55_000, 9.5, 0.95),
        (64, 18, 55_000, 11.88, 0.997),
        (8, 2, 40, 0.3, 0.0),
        (4, 1, 12, 1.0, 1.0),
    ):
        bank = GlobalDynamicHopfieldBank(
            GlobalDynamicConfig.auto(
                dim=dim, max_memories=20, initial_memories=2, min_active_memories=1
            )
        )
        bank.mask[:active] = True
        bank.variance_scale.fill_(scale)
        beta_read, beta_write = bank.resolve_betas()
        process, observation, structural = bank.resolve_noises(accuracy)
        support, effective, kish = bank.resolve_support_thresholds(samples)
        p_min, p_max = bank.resolve_uncertainty_bounds()
        cases.append(
            {
                "dim": dim,
                "active": active,
                "samples": samples,
                # Read back the stored float32 value used by the reference.
                "variance_scale": bank.resolve_variance_scale(),
                "accuracy": accuracy,
                "beta_read": beta_read,
                "beta_write": beta_write,
                "process_noise": process,
                "observation_noise": observation,
                "structural_noise": structural,
                "min_mass": support,
                "min_squared_mass": effective,
                "min_effective_samples": kish,
                "uncertainty_min": p_min,
                "uncertainty_max": p_max,
                "smoothing": bank.resolve_alphas()[0],
                "repulsion_similarity": bank.resolve_tau_sim(),
                "split_uncertainty": bank.resolve_tau_uncert(accuracy),
                "split_scales": [
                    [norm, sigma, auto_split_scale(norm, sigma, tau_sim=0.85)]
                    for norm, sigma in ((4.0, 2.0), (0.1, 5.0), (30.0, 0.5), (3.0, 0.0))
                ],
            }
        )
    return cases


def start_case() -> dict:
    """Seed the reference bank and record the centroids it started from."""
    import torch
    from hopfieldpc import GlobalDynamicConfig, GlobalDynamicHopfieldBank
    from hopfieldpc.functional import kmeans_prototypes

    rng = torch.Generator().manual_seed(11)
    modes = 3.0 * torch.randn(4, 5, generator=rng)
    points = modes.repeat(10, 1) + torch.randn(40, 5, generator=rng) + 2.0
    bank = GlobalDynamicHopfieldBank(
        GlobalDynamicConfig.auto(dim=5, max_memories=7, initial_memories=4)
    )
    bank.initialize_from_embeddings(points, seed=0)
    drawn = kmeans_prototypes(
        points, 4, generator=torch.Generator().manual_seed(0), iters=0
    )
    return {
        "latents": points.tolist(),
        "centroids": drawn.tolist(),
        "memory": bank.values.tolist(),
        "active_mask": bank.mask.tolist(),
        "uncertainty": bank.uncertainty.tolist(),
        "center": bank.center.tolist(),
        "variance_scale": bank.resolve_variance_scale(),
    }


def _snapshot(bank) -> dict:
    return {
        "memory": bank.values.tolist(),
        "velocity": bank.velocity.tolist(),
        "uncertainty": bank.uncertainty.tolist(),
        "active_mask": bank.mask.tolist(),
        "center": bank.center.tolist(),
        "variance_scale": bank.resolve_variance_scale(),
    }


def update_case() -> dict:
    """Apply four batch writes to a bank with a gap and two close prototypes."""
    import torch
    from hopfieldpc import GlobalDynamicConfig, GlobalDynamicHopfieldBank
    from hopfieldpc.functional import online_similarity_penalty_step

    rng = torch.Generator().manual_seed(23)
    bank = GlobalDynamicHopfieldBank(
        GlobalDynamicConfig.auto(dim=5, max_memories=6, initial_memories=2)
    )
    bank.center.copy_(torch.randn(5, generator=rng))
    bank.variance_scale.fill_(1.7)
    bank.center_initialized = bank.initialized = True
    directions = 2.0 * torch.randn(3, 5, generator=rng)
    # Slots 0 and 4 nearly coincide, so the repulsion acts. Slots 2 and 5 are free.
    close = directions[0] + 0.1 * torch.randn(5, generator=rng)
    for slot, offset in zip((0, 1, 3, 4), (*directions, close), strict=True):
        bank._activate_slot(slot, bank.center + offset)
    bank.velocity[bank.mask] = 0.1 * torch.randn(4, 5, generator=rng)
    bank.uncertainty[bank.mask] = 1.7 * torch.rand(4, generator=rng)
    case = {"start": _snapshot(bank), "steps": []}

    repelled, loss = online_similarity_penalty_step(
        bank.values,
        bank.center,
        bank.mask,
        tau_sim=bank.resolve_tau_sim(),
        lambda_sim=bank.resolve_lambda_sim()[0],
        scale_by_norm=True,
    )
    if loss <= 0:
        raise RuntimeError("The repulsion case has no overlapping prototypes.")
    case["repelled"] = repelled.tolist()

    for accuracy in (0.0, 0.5, 0.9375, 1.0):
        chosen = directions[torch.randint(0, 3, (16,), generator=rng)]
        latents = bank.center + chosen + torch.randn(16, 5, generator=rng)
        weights, similarities = bank.compute_responsibilities(latents)
        bank.online_update(latents, task_score=accuracy)
        case["steps"].append(
            {
                "latents": latents.tolist(),
                "accuracy": accuracy,
                "responsibilities": weights.tolist(),
                "similarities": similarities.tolist(),
                "end": _snapshot(bank),
            }
        )
    return case


def read_cases() -> list[dict]:
    """Read a bank with free slots, with one pass and with three."""
    import torch
    from hopfieldpc import GlobalDynamicConfig, GlobalDynamicHopfieldBank

    cases = []
    for passes in (1, 3):
        rng = torch.Generator().manual_seed(31)
        bank = GlobalDynamicHopfieldBank(
            GlobalDynamicConfig.auto(
                dim=5, max_memories=6, initial_memories=2, num_updates=passes
            )
        )
        bank.center.copy_(torch.randn(5, generator=rng))
        bank.center_initialized = bank.initialized = True
        for slot in (0, 2, 5):
            bank._activate_slot(slot, bank.center + 2 * torch.randn(5, generator=rng))
        query = bank.center + torch.randn(9, 5, generator=rng)
        retrieved, weights = bank.retrieve(query)
        cases.append(
            {
                "num_updates": passes,
                "query": query.tolist(),
                "memory": bank.values.tolist(),
                "center": bank.center.tolist(),
                "active_mask": bank.mask.tolist(),
                "retrieved": retrieved.tolist(),
                "weights": weights.tolist(),
            }
        )
    return cases


def _full_snapshot(bank) -> dict:
    return {
        **_snapshot(bank),
        "smoothed_mass": bank.smoothed_mass_first_order.tolist(),
        "smoothed_squared_mass": bank.smoothed_mass_second_order.tolist(),
        "has_history": bank.has_smoothed_history.tolist(),
        "starvation_streaks": bank.starvation_streak.tolist(),
        "merge_streaks": bank.coal_persistence.tolist(),
    }


def structure_cases() -> list[dict]:
    """Run epoch-end adaptation until every structure rule has been used."""
    import torch
    from hopfieldpc import GlobalDynamicConfig, GlobalDynamicHopfieldBank

    dim, cases = 8, []
    axes = torch.eye(dim)
    # Slots 0 and 1 overlap, slot 3 covers two modes, slot 4 has no latents.
    layout = {
        0: axes[0],
        1: axes[0] + 0.1 * axes[5],
        3: (axes[1] + axes[2]) / 2**0.5,
        4: -axes[7],
        6: axes[3],
    }
    # The short run has fewer samples than dimensions.
    for samples, epochs in ((240, 4), (6, 1)):
        rng = torch.Generator().manual_seed(samples)
        bank = GlobalDynamicHopfieldBank(
            GlobalDynamicConfig.auto(dim=dim, max_memories=8, initial_memories=2)
        )
        bank.center.fill_(0.5)
        bank.variance_scale.fill_(1.2)
        bank.center_initialized = bank.initialized = True
        for slot, direction in layout.items():
            bank._activate_slot(slot, bank.center + 3.0 * direction)
            # Slot 4 must starve, so keep it below the split threshold.
            bank.uncertainty[slot] = 0.02 if slot == 4 else 0.2 + 0.05 * slot
        for epoch in range(1, epochs + 1):
            modes = torch.arange(samples) % 4
            noise = 0.4 * torch.randn(samples, dim, generator=rng)
            latents = bank.center + 3.0 * axes[modes] + noise
            case = {
                "latents": latents.tolist(),
                "accuracy": 0.9 + 0.02 * epoch,
                "allow_split": epoch < 4,
                "start": _full_snapshot(bank),
            }
            result = bank.adapt_structure(
                latents,
                epoch=epoch,
                task_score=case["accuracy"],
                allow_spawn=case["allow_split"],
            )
            case["end"] = _full_snapshot(bank)
            case["pruned"] = result["pruned"]
            case["merged"] = result["coalesced"]
            case["split_pairs"] = [
                [event["parent_slot"], event["child_slot"]]
                for event in result["spawn_events"]
            ]
            cases.append(case)
    totals = [
        sum(case["pruned"] for case in cases),
        sum(case["merged"] for case in cases),
        sum(len(case["split_pairs"]) for case in cases[:-1]),
        len(cases[-1]["split_pairs"]),
    ]
    print("structure cases: pruned, merged, split, split with few samples:", totals)
    if not all(totals):
        raise RuntimeError("The structure cases must use every rule.")
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if _git(args.reference, "status", "--porcelain", "--untracked-files=no"):
        parser.error("The reference checkout has modified files.")
    sys.path.insert(0, str(args.reference.resolve() / "src"))

    import torch

    torch.set_num_threads(1)
    values = {
        "reference": {
            "repository": "https://github.com/iCog-Labs-Dev/hopfieldpc-memory-core",
            "commit": _git(args.reference, "rev-parse", "HEAD"),
            "torch": torch.__version__,
        },
        "thresholds": threshold_cases(),
        "start": start_case(),
        "update": update_case(),
        "structure": structure_cases(),
        "read": read_cases(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(values, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Saved {args.output} from {values['reference']['commit']}")


if __name__ == "__main__":
    main()
