# Humanoid Payload Robustness: Do Locomotion Policies Survive Symmetric and Asymmetric Payloads, and at What Energy Cost?

[![tests](https://github.com/MHKhan50/humanoid-payload-robustness/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/humanoid-payload-robustness/actions/workflows/tests.yml)

**Status: v0.1, method and code. No results yet; the Kaggle training runs are pending.**

A humanoid robot that carries a box, a tool bag or a battery pack on one side has a heavier body and a shifted centre
of mass. A walking policy learned on the bare robot may fall, slow down or burn much more energy. Domain
randomisation, training on many random body variations, is the usual answer, but it has a price: a policy trained to
cope with everything may walk less efficiently when nothing is wrong, and it may still fail on loads outside the
range it saw.

## Research questions

1. How quickly does a locomotion policy trained without payloads fail as symmetric and asymmetric torso payloads grow?
2. Does payload randomisation in training prevent those failures, both inside the randomised range and on held-out
   payloads that are heavier or more one-sided than anything seen in training?
3. What does randomisation cost in energy (cost of transport) on the unloaded robot?

## Method

- **Environments:** Gymnasium MuJoCo `Humanoid-v5` (17 actuated joints, 42 kg), with `Walker2d-v5` (planar biped)
  and `Ant-v5` (quadruped) to see whether the effect is specific to two-legged walking.
- **Payload model** (`src/hpr/payload.py`): extra torso mass as a fraction of the robot's total mass, and an offset
  of the torso's centre of mass (the payload sits off to one side; fore-aft for the planar Walker2d, where a sideways
  shift would have no effect). Changes are made to the MuJoCo model at
  every reset and undone before the next one.
- **Training conditions** (`src/hpr/conditions.py`): `nominal` (never sees a payload) and `randomised` (mass 0-15% of
  body mass, lateral offset -0.10 to +0.10 m, sampled every episode). SAC (stable-baselines3); 5 seeds per condition for the Humanoid, 3 for Walker2d and Ant.
- **Evaluation grid:** mass 0, 5, 10, 15, 20, 30% and offset 0, 0.10, 0.20 m (16 payloads, 10 episodes each).
  Payloads with mass above 15% or offset above 0.10 m are **held out**: the randomised policy never saw them.
- **Metrics** (`src/hpr/metrics.py`): fall rate (episode ends early because the torso height leaves the healthy
  range), distance walked in 1,000 steps, and cost of transport, the positive mechanical work of the actuators
  divided by weight times distance (dimensionless; lower is more efficient).

## Run it

Tests run on a laptop CPU in under a second and need no training libraries:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Training runs on Kaggle. Each notebook embeds the current `src/hpr` package (`python tools/make_notebooks.py`
rebuilds them; CI checks they are up to date), so Kaggle does not need access to this repository:

| Kaggle notebook | Environment | Seeds | Hardware |
|---|---|---|---|
| `hpr-walker2d-cpu` | Walker2d-v5, 300k steps | 0, 1, 2 | CPU |
| `hpr-humanoid-gpu-seed0` | Humanoid-v5, up to 1M steps | 0 | GPU |
| `hpr-humanoid-gpu-seed1` | Humanoid-v5, up to 1M steps | 1 | GPU |
| `hpr-humanoid-cpu-seed2` | Humanoid-v5, up to 1M steps | 2 | CPU |
| `hpr-humanoid-cpu-seed3` | Humanoid-v5, up to 1M steps | 3 | CPU |
| `hpr-humanoid-cpu-seed4` | Humanoid-v5, up to 1M steps | 4 | CPU |
| `hpr-ant-cpu` | Ant-v5, 300k steps | 0, 1, 2 | CPU |

Each run has a wall-clock budget; the number of training steps actually reached is recorded in `train_*.json`.

## Limitations

- Simulation only. MuJoCo's humanoid is a simplified model without real actuator limits, battery or foot sensors;
  no physical robot was used.
- The payload is a rigid change of torso mass and centre of mass, not a separate object that can swing or slip.
- Results will hold for SAC with default hyperparameters and these budgets; other algorithms or longer training may
  behave differently.

## Licence

MIT. See [LICENSE](LICENSE).

## Authors

**Muzammal Hussain** — Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: 0009-0001-2570-5686).
