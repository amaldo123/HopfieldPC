# Step 9 — Dynamic Hopfield memory

The dynamic bank stores prototypes of one hidden layer and adjusts their number during training. It uses no class-specific slots. It follows Experiment 4 of `hopfieldpc-memory-core` at commit `24ef028a3f1989124eb54d0fecc944d80856b208`. The network trains with FabricPC's PC inference and local weight updates. The bank only observes that run, so the weights are the same with or without it. [Observer](../../fabricpc/training/hopfield_dynamic.py)

The feature is off by default. Pass `hopfield_dynamic` to `train` to use it.

## What happens during training

For each batch:

1. A label-free forward pass gives the embedding and the prediction accuracy $A$.
2. The usual PC step runs. It has no access to the bank.
3. The bank writes the batch. Before the warm-up ends, this does nothing.

`write_source` selects what the bank writes. `"forward"` uses the embedding from step 1. `"settled"` uses the latent after inference with the label clamped, so **settled prototypes carry label information**. The epoch-end pass uses the same source.

At the end of each full epoch, the trainer encodes the training set with the epoch's final weights. After the warm-up epoch, this sets the shared center $\mu$, the variance scale $s$, and the first prototypes by k-means++. After later epochs, it updates the structure.

## Batch write

With centered unit vectors $\tilde z_i$ and $\tilde m_j$, embedding width $D$, and $K$ active slots, the soft weights are

```math
r_{ij}=\operatorname{softmax}_j\left(\beta_w\,\tilde z_i^\top\tilde m_j\right),\qquad \beta_w=1.5\sqrt D+\ln K .
```

Each slot has a weighted batch mean $\bar z_j$ and a support $\rho_j=\sum_i r_{ij}^2/\sum_i r_{ij}$. The observation noise is $R=1-A$ plus a small constant.

```math
\begin{aligned}
k_j&=\frac{P_j}{P_j+R/\rho_j}, & v_j&\leftarrow\gamma^{\rho_j}v_j+(1-\gamma^{\rho_j})(\bar z_j-m_j),\\
m_j&\leftarrow m_j+k_jv_j, & P_j&\leftarrow(1-k_j)P_j+\rho_j\,sQ .
\end{aligned}
```

The formulas omit the stabilizing constants and the limits on $P_j$. One small gradient step then pushes apart prototypes whose similarity exceeds 0.85. A batch with a nonfinite value leaves the whole state unchanged. [Batch update](../../fabricpc/hopfield/dynamic_update.py)

## Structure changes

These rules run in order at the end of an epoch. [Structure rules](../../fabricpc/hopfield/dynamic_structure.py)

1. **Uncertainty.** Raise $P_j$ for slots whose embeddings are widely spread.
2. **Prune.** Remove slots with too little support for two epochs.
3. **Merge.** Fuse pairs with similarity above 0.95 for two epochs.
4. **Split.** Divide uncertain, well-supported slots along their main axis. The run's last epoch does not split.

The active count stays between `min_active_memories` and `max_memories`. The remaining thresholds are computed from the data. [Thresholds](../../fabricpc/hopfield/dynamic_thresholds.py)

## Train and test

```python
from fabricpc.hopfield import HopfieldDynamicConfig, initialize_hopfield_dynamic
from fabricpc.nodes import insert_hopfield_read
from fabricpc.training import evaluate, train

config = HopfieldDynamicConfig(node_name="embedding")
result = train(
    params, structure, train_loader, optimizer, {"num_epochs": 10}, train_key,
    hopfield_dynamic={"bank": config},
    hopfield_dynamic_state={"bank": initialize_hopfield_dynamic(config, 64)},
    hopfield_dynamic_loader=fixed_order_loader,
)
bank = result.hopfield_dynamic_state["bank"]
read_structure, read_params = insert_hopfield_read(structure, result.params, config)
metrics = evaluate(
    read_params, read_structure, test_loader, {}, eval_key, algorithm="backprop",
    node_buffers={"hopfield_read": bank.node_buffers()},
)
```

- `algorithm="backprop"` makes `evaluate` take a single forward pass. It computes no gradients.
- `fixed_order_loader` must be separate from a shuffling `train_loader`. An extra pass would advance its shuffle and change later batches.
- Several banks can share one run. Give each one a name.
- To train in parts, set `config["total_epochs"]` to the length of the whole run. Pass back the parameters, the optimizer state, the bank, and `start_epoch`.
- `adapt_structure=False` gives Experiment 4's fixed-capacity control. It still applies the batch writes.

The read node replaces the embedding with a weighted sum of prototypes, using $\beta_r=\sqrt D+\ln K$. It never writes to the bank. muPC graphs are not supported. [Read node](../../fabricpc/nodes/hopfield_read.py)

```bash
python examples/hopfield_dynamic_bank.py
```

## Warm-up length

The shared center never moves after the warm-up, as in Experiment 4. If the embedding mean is still moving quickly at that point, the read fails. Check this before you shorten an epoch or change the solver.

We measured this on MNIST with the PC solver, seed 0, on a CPU. With 30 steps per epoch, the memory read fell from 52.5% to 9.3% validation accuracy in epoch 2, while the network without memory rose to 82.7%. The PyTorch reference gave the same 9.3% on the same recorded embeddings. In a separate 240-step run, we compared the mean embedding at several steps with the mean at step 240:

| Center fixed at step | Distance to the mean at step 240, relative to the spread |
|---:|---:|
| 30 | 1.29 |
| 60 | 0.70 |
| 120 | 0.25 |
| 225 | 0.19 |

The full MNIST runs below have 430 steps per epoch. **One warm-up epoch, the default, was not always enough.** The shift is the distance from the fixed center to the current mean validation embedding, relative to the spread:

| Seed | Energy, epoch 1 | Shift in epoch 2, warm-up 1 | Dynamic forward, final test, warm-up 1 | Same, warm-up 2 |
|---:|---:|---:|---:|---:|
| 0 | 0.60 | 0.23 | 97.72% | 97.42% |
| 1 | 0.39 | 0.24 | 97.84% | 97.75% |
| 2 | 3.24 | 1.98 | 9.74% | 96.93% |
| 3 | 0.46 | 0.22 | 97.18% | 97.07% |
| 4 | 1.70 | 1.03 | 96.56% | 97.01% |

Seed 2 never recovered. Seed 4 fell to 84.86% validation accuracy in epoch 2 and recovered later. With a warm-up of 2 or 3 epochs, the shift stayed at or below 0.32 and no Dynamic bank collapsed. If the energy is still falling quickly after the first epoch, use a longer warm-up.

## MNIST results

Five seeds, 10 epochs each, on a Tesla T4. All memories of a seed observe the same network. The standard deviation is over seeds.

| Warm-up epochs | Memory | Validation mean | Test mean | Test standard deviation | Lowest test seed |
|---:|---|---:|---:|---:|---:|
| - | No memory | 98.62% | 98.84% | 0.08% | 98.73% |
| 1 | Fixed | 80.61% | 80.87% | 32.09% | 23.86% |
| 1 | Dynamic, forward writes | 79.79% | 79.81% | 39.17% | 9.74% |
| 1 | Dynamic, settled writes | 79.70% | 79.71% | 39.12% | 9.74% |
| 2 | Fixed | 93.05% | 93.55% | 5.11% | 87.34% |
| 2 | Dynamic, forward writes | 96.99% | 97.24% | 0.34% | 96.93% |
| 2 | Dynamic, settled writes | 96.82% | 97.17% | 0.52% | 96.38% |
| 3 | Fixed | 93.06% | 93.42% | 4.96% | 87.36% |
| 3 | Dynamic, forward writes | 96.99% | 97.34% | 0.42% | 96.83% |
| 3 | Dynamic, settled writes | 97.10% | 97.32% | 0.43% | 96.85% |

Mean test accuracy under corruption, with a warm-up of 2 epochs:

| Corruption | Level | No memory | Fixed | Dynamic, forward writes | Dynamic, settled writes |
|---|---:|---:|---:|---:|---:|
| Gaussian | 0.2 | 96.48% | 91.59% | 95.10% | 95.19% |
| Gaussian | 0.3 | 80.79% | 83.76% | 85.74% | 85.85% |
| Gaussian | 0.5 | 33.88% | 43.96% | 44.17% | 43.13% |
| Salt and pepper | 0.05 | 84.36% | 81.74% | 82.97% | 82.77% |
| Salt and pepper | 0.2 | 47.07% | 52.97% | 51.82% | 51.61% |
| Salt and pepper | 0.3 | 31.41% | 37.81% | 37.39% | 36.81% |
| Occlusion | 7 | 92.66% | 87.90% | 91.24% | 90.88% |
| Occlusion | 14 | 56.93% | 58.06% | 60.07% | 59.43% |

- **Clean images.** Every memory scores below the network without memory. With a warm-up of 2 or 3, Dynamic loses about 1.5 to 1.7 points.
- **Corrupted images.** Dynamic is worse under mild corruption and better under strong corruption. Fixed memory gains about as much under strong noise.
- **Dynamic against fixed.** In 5 of the 15 fixed banks, test accuracy ended between 87% and 89%. The Dynamic banks with the same seed and warm-up reached 96.4% to 97.7%. In the other runs with a warm-up of 2 or 3, the two are close.
- **Write source.** Forward and settled writes give similar results, although settled writes use the labels.

## Verification

- **Reference values.** [The export script](../../scripts/export_hopfield_dynamic_reference.py) runs the PyTorch reference and saves its inputs and outputs. The tests read [that file](../../tests/reference/hopfield_dynamic.json) and compare with a tolerance of 1e-5. The package and the tests do not import the reference.
- **Training.** Tests check equal weights with and without banks, exact resume, both write sources, skipped batches, and the active count limits.
- **MNIST.** [The runner](../../experiments/hopfield/dynamic/run_mnist.py) compares no memory, fixed memory, and both Dynamic write sources, with warm-ups of 1, 2, and 3 epochs.
