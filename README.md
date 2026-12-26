# Humanoid Payload Robustness: Do Locomotion Policies Survive Symmetric and Asymmetric Payloads, and at What Energy Cost?

[![tests](https://github.com/MHKhan50/humanoid-payload-robustness/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/humanoid-payload-robustness/actions/workflows/tests.yml)

**Status: Humanoid results in (5 seeds). Running: Walker2d and Ant again after a fix (see Results), and a wider training range on the Humanoid.**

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
- **Wide range (v0.3):** a third condition, `wide` (mass 0-30%, offset -0.20 to +0.20 m), asks whether training on
  a range twice as wide covers the heavy loads that the standard range misses, and what it costs on light loads.
- **Evaluation grid:** mass 0, 5, 10, 15, 20, 30% and offset 0, 0.10, 0.20 m (16 payloads, 10 episodes each).
  Payloads with mass above 15% or offset above 0.10 m are **held out**: the randomised policy never saw them.
- **Metrics** (`src/hpr/metrics.py`): fall rate (episode ends early because the torso height leaves the healthy
  range), distance walked in 1,000 steps, and cost of transport, the positive mechanical work of the actuators
  divided by weight times distance (dimensionless; lower is more efficient).

## Results: Humanoid-v5 (5 seeds)

SAC was trained for up to 1M steps per run on Kaggle (seeds 0 and 1 on a T4 GPU reached 1M steps in about
3.5 hours each; seeds 2 to 4 on CPU stopped at their time budget after 640k to 774k steps). All ten policies walk on
the unloaded robot (final training returns 4,100 to 5,100), slowly: about 0.4 m/s. Each policy was then run for 10
episodes on each of the 16 payloads. Intervals are 95% bootstrap intervals over the five seeds.

![Falls, distance and energy under payloads](results/humanoid/payload_robustness.png)

| Payload (mass, offset) | Split | Falls, nominal | Falls, randomised | Difference |
|---|---|---|---|---|
| none | in range | 20% [0, 48] | 20% [4, 36] | 0 [−36, +32] |
| 5%, centred | in range | 68% [48, 84] | 20% [4, 36] | **−48 [−58, −38]** |
| 5%, 0.2 m off-centre | held out | 74% [52, 94] | 24% [8, 44] | **−50 [−68, −32]** |
| 10%, centred | in range | 88% [68, 100] | 54% [34, 72] | **−34 [−58, −16]** |
| 10%, 0.2 m off-centre | held out | 90% [78, 100] | 42% [18, 64] | **−48 [−64, −32]** |
| 15%, centred | in range | 96% [88, 100] | 86% [62, 100] | −10 [−36, +10] |
| 20%, centred | held out | 86% [58, 100] | 100% [100, 100] | +14 [0, +42] |
| 30%, centred | held out | 98% [94, 100] | 100% [100, 100] | +2 [0, +6] |

All 16 cells are in `results/humanoid/summary.json`.

**Findings.**
1. **A policy trained without payloads is fragile.** A load of only 5% of body mass (about 2 kg) raises its falls
   from 20% to 68%, and 10% to 88%.
2. **Randomising the payload in training removes most of that fragility for light and moderate loads**: falls drop
   by 34 to 66 percentage points at 5% and 10% of body mass.
3. **It also covers loads that are more one-sided than any seen in training.** With the payload 0.2 m off-centre,
   twice the largest offset used in training, the randomised policy falls about as often as with a centred load
   (24% and 42%). The lateral offset generalises; the mass does not.
4. **It does not extend to heavier loads.** At the edge of the training range (15%) both policies fall in most
   episodes, and above it (20% and 30%) both fall nearly always. The randomised policy still walks 1.7 to 3.1 times as
   far before falling.
5. **No clear energy price on the unloaded robot.** Its cost of transport is higher on average (4.8 against 4.0),
   but it ranges from half to twice the nominal value from seed to seed, and the 95% interval of the mean ratio
   (−17% to +82%) includes no change. Five seeds cannot tell whether randomisation costs energy.

## Results: Walker2d-v5 and Ant-v5 (re-run pending)

The first Walker2d and Ant runs showed identical results for every offset. The reason: MuJoCo compiles the torso of
these two models with its inertial frame equal to the body frame and then ignores the inertial position, so the
offset never reached the simulation (the Humanoid torso is compiled differently and was not affected). The payload
model now clears that flag, and a test checks that the simulated centre of mass moves for all three robots. Both runs
are being repeated; the mass-only part of the first runs is not reported, because the randomised policies were
also trained without a working offset.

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
| `hpr-humanoid-wide-gpu-seed0`, `-seed1` | Humanoid-v5, wide range, up to 1M steps | 0, 1 | GPU |
| `hpr-humanoid-wide-cpu-seed2`, `-seed3`, `-seed4` | Humanoid-v5, wide range, up to 1M steps | 2, 3, 4 | CPU |

Each run has a wall-clock budget; the number of training steps actually reached is recorded in `train_*.json`.
`bash tools/launch_kaggle.sh <name> ...` pushes only the named notebooks. `python -m hpr.report results/humanoid`
rebuilds the summary and figure from the evaluation CSVs.

## Limitations

- Simulation only. MuJoCo's humanoid is a simplified model without real actuator limits, battery or foot sensors;
  no physical robot was used.
- The payload is a rigid change of torso mass and centre of mass, not a separate object that can swing or slip.
- SAC with default hyperparameters and these budgets; three of the five Humanoid seeds stopped before 1M steps.
  Other algorithms or longer training may behave differently.
- Ten episodes per seed and payload, five seeds: differences under about 20 points in fall rate are not resolved.

## Licence

MIT. See [LICENSE](LICENSE).

## Authors

**Muzammal Hussain** — Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: 0009-0001-2570-5686).
