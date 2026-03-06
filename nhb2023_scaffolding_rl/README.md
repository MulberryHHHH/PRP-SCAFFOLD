# nhb2023_scaffolding_rl — scaffolding cooperation (RL reproduction)

A small, runnable reproduction scaffold for the **cooperative network game** + a trainable **social planner**.

> Note: this repo is **minimal**. The paper’s full system uses a GraphNet-based planner and calibrated human behavior.
> Here we provide:
> - an SI-inspired environment (`env_coopnet.py`)
> - three baselines (static / random / cooperative clustering)
> - an RL planner (A2C) as a stand-in “learned planner”
> - one-command experiment runner that outputs the four curves + summary CSVs

## What you asked to reproduce (4 conditions)

1. **Static Network**: no recommendations (network stays as it evolves only via acceptance mechanics)
2. **Random Recommendations**: randomly recommend changes for ~30% of candidate edges
3. **Cooperative Clustering**: rule-based isolation of defectors / clustering of cooperators
4. **Learned Planner**: an RL planner trained to maximize social welfare (proxy for GraphNet planner in this minimal code)

## Setup

```bash
python -m pip install --user -r requirements.txt
```

PyTorch is recommended (this environment has it already). If missing, install separately.

## Run (one command)

```bash
python run_experiments.py --seed 0 --episodes 200 --horizon 200 --a2c_steps 200000 --out runs/exp1
```

Outputs:
- `runs/exp1/summary.csv` — start/end cooperation for each condition
- `runs/exp1/trajectories.csv` — mean cooperation rate per timestep

Quick smoke test (fast):

```bash
python run_experiments.py --seed 0 --episodes 20 --horizon 50 --a2c_steps 5000 --out runs/exp_quick
```

## Interpreting results

The canonical paper numbers you summarized (e.g., Static 72.2%→42.8%, Random→57.0%, Coop clustering→61.2%, GraphNet→77.7%) come from **calibrated human trajectories + the exact DeepMind implementation**.

This minimal repo’s 4-condition runner is intended to:
- reproduce the **qualitative comparison** (baselines vs learned planner), and
- provide an executable scaffold that can be extended into a closer reproduction by:
  - swapping node bots for **human per-round cooperation trajectories** (data-driven), and
  - replacing A2C MLP planner with a **GraphNet planner**.

## Files

- `env_coopnet.py` — cooperative network game environment (node bots + network dynamics)
- `baselines.py` — static / random / cooperative-clustering planners
- `a2c_planner.py` — A2C planner implementation
- `run_experiments.py` — runs 4 conditions, writes CSV outputs
- `train_a2c.py` — standalone trainer (legacy / optional)
- `plot_results.py` — simple plotting helper (optional)

## Next (to match the paper’s reported percentages)

To numerically match the paper’s 72.2→42.8 etc. you need the **original human dataset** and the paper’s precise acceptance / recommendation / bot calibration.
If you provide the raw human-round cooperation trajectories (or point to where they are in the repo), we can implement your “hybrid method”:
- use real per-round cooperation rates
- add group-level stochastic variation (std ≈ 8–9%)
- keep network evolution dynamics
