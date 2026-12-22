# Human Brain Simulation

**Bio-inspired sparse spiking neural network** — extracting the statistical laws of the real *Drosophila* connectome and turning them into a trainable, event-driven SNN that matches dense MLP accuracy at **2 orders of magnitude lower energy**.

Part of the **AwareLiquid** bio-inspired AI research family (see [M1: MT-LNN](https://github.com/AwareLiquid/M1), [M2](https://github.com/AwareLiquid/M2)).

---

## Core result (updated 2026-12-23)

Sparse spiking SNN (surrogate-gradient trained, long-tail + E/I masks derived from the real MaleCNS connectome) vs dense MLP. The 24h auto-training run (504 jobs, 0 errors, 21 seeds per config) refreshed the canonical weights and found a higher-accuracy `hid1000 / density 10%` configuration; see [`auto_training/README.md`](auto_training/README.md) and release [`training-2026-12-18`](https://github.com/AwareLiquid/human-brain-simulation/releases/tag/training-2026-12-18).

| Task | Dense MLP (documented) | Sparse SNN best (`hid1000_d10`) | Canonical (`hid800_d5`) |
|---|---|---|---|
| MNIST (2-layer) | 98.32% | **97.79%** (21-seed mean 97.61%) | 96.94% |
| Fashion-MNIST | 87.56% | **88.01%** (21-seed mean 87.63%) | 86.99% |

Energy saving is a trade-off: under the repo's analytic 45nm CMOS model (vs the documented `784→800→10` dense MLP baseline), the best 10%-density models save **~45× (MNIST) / ~41× (Fashion-MNIST)**, while the canonical 5%-density models retain **~105× / ~108×**. These are model-based estimates, not hardware measurements.

**Takeaway**: brain-inspired sparsity + event-driven spikes deliver near-lossless accuracy at up to ~2 orders of magnitude lower estimated energy; the new higher-density best models trade some of that energy advantage for another ~1 accuracy point.

---

## What this repo proves (and disproves)

A systematic investigation into whether the real connectome topology is a "naturally optimal sparse compute graph":

1. **Disproved**: MaleCNS topology, as a *static* structure, carries **no measurable advantage** over random / structured-sparse graphs (5 experiments: classification, temporal, robustness, sample-efficiency, plasticity — all indistinguishable).
2. **Extracted**: the topology's *statistical laws* that DO matter for architecture design:
   - sparsity **0.09%**, long-tail degree distribution (scale-free, max/mean ≈ 75)
   - strong **small-worldness** (clustering 6.65× random, path length 2.39)
   - **E/I ratio 60/40**
3. **Built**: a trainable sparse SNN from these laws → near-lossless accuracy at up to ~10²× estimated energy savings.

---

## Project structure

```
awareliquid/           Reusable library (pip-installable style)
  __init__.py
  masks.py             Mask generators (long-tail + small-world + E/I)
  neurons.py           LIF neuron (surrogate gradient)
  layers.py            Sparse LIF layer (dense train / sparse inference)
  models.py            Multi-layer sparse SNN
  recurrent.py         Recurrent SNN (temporal input, small-world)
benchmark.py           Multi-layer validation + sparse-vs-dense speed test
full_benchmark.py      Full-data training
sequential_mnist.py    sMNIST temporal task (recurrent SNN vs GRU)
convert_snn.py         ANN→SNN conversion (feedforward, firing-rate coding)
recurrent_conversion.py  ANN→SNN conversion (recurrent)
spike_recurrent.py     Spike-based recurrent training (conversion init + fine-tune)
scale_benchmark.py     Depth/width scaling curve
pipeline.py            MaleCNS feather → signed sparse adjacency matrix
engine.py              LIF reservoir engine + 3 topology generators
bakeoff.py             Experiment 1: static classification bake-off
bakeoff_temporal.py    Experiment 2a: temporal (Poisson spike) bake-off
bakeoff_properties.py  Experiment A/B: robustness + sample efficiency
bakeoff_plasticity.py  Experiment C: Hebbian plasticity
graph_stats.py         Topology statistical laws (sparsity, small-world, E/I)
energy.py              Energy model (45nm CMOS, Horowitz 2014)
sparse_snn.py          Trainable sparse SNN (surrogate gradient)
recurrent_snn.py       Recurrent SNN (small-world recurrent connections)
capability.py          Capability ceiling (larger training)
full_train.py          Full-data MNIST training
fashion_snn.py         Fashion-MNIST (harder task) bake-off
EXPERIMENTS.md         Full experiment report (all result tables)
auto_training/         24h unattended training driver, logs, and 504-job results
download_data.py       Download all datasets
```

---

## Quick start

```bash
# 1. environment
uv venv --python 3.12 .venv
uv pip install --python .venv numpy scipy pandas pyarrow torch

# 2. download data (~1.1 GB MaleCNS connectome + MNIST + Fashion-MNIST)
python download_data.py

# 3. build the connectome adjacency matrix
python pipeline.py

# 4. run the core bake-off (static classification)
python bakeoff.py

# 5. the headline result (trainable sparse SNN vs dense MLP)
python full_train.py          # MNIST, full data
python fashion_snn.py         # Fashion-MNIST, harder task

# 6. 24h auto-training sweep (results.jsonl; checkpoints saved under checkpoints/auto/)
python auto_training/run_training.py
```

---

## Data

- **MaleCNS v1.0** — full male *Drosophila* CNS connectome (165,122 neurons, ~24.5M connections), CC-BY 4.0, HHMI Janelia / Cambridge / Google Research. Source: <https://male-cns.janelia.org/>
- MNIST, Fashion-MNIST — standard benchmarks.

## Method notes

- LIF neurons, hard reset, α-decay. Parameters follow Shiu et al. *Nature* 2024 (the canonical fly-brain LIF model).
- Surrogate-gradient training (straight-through estimator with sigmoid gradient) for the trainable SNN.
- Energy model: 45nm CMOS (Horowitz 2014) — MAC 3.7 pJ, addition 0.9 pJ. Sparse SNN does event-driven **additions only**; dense MLP does **MACs** per connection.

## License

MIT. MaleCNS data is CC-BY 4.0 (see source).
