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
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(values, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Saved {args.output} from {values['reference']['commit']}")


if __name__ == "__main__":
    main()
