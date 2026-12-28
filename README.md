# Humanoid Payload Robustness: Do Locomotion Policies Survive Symmetric and Asymmetric Payloads, and at What Energy Cost?

[![tests](https://github.com/MHKhan50/humanoid-payload-robustness/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/humanoid-payload-robustness/actions/workflows/tests.yml)

**Status: equal-budget Humanoid results in (every policy trained for the full 1M steps; nominal 4 seeds, randomised and wide 5). Running: seed 2 of nominal is being collected, seeds 5 and 6 of all three conditions, and Walker2d and Ant again after a fix.**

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
  divided by weight times distance (dimensionless; lower is more efficient). Because a robot can avoid falling by
  standing still, an episode also counts as **walked** only if the robot did not fall and covered at least 2 m in
  1,000 steps (about a third of its unloaded pace).

## Results: Humanoid-v5, equal training budget (1M steps for every policy)

Every policy here was trained for the full 1M SAC steps: seeds 0 and 1 from the first runs (GPU), and seeds 2 to 4
re-run to 1M steps for nominal and randomised (the first CPU runs had stopped at 640k to 774k steps). Nominal has
four seeds so far (0, 1, 3, 4; seed 2 is being collected), randomised and wide five. Final training returns: nominal
4,840 to 5,230, randomised 4,500 to 5,040, wide 4,270 to 4,770. Each policy ran 10 episodes on each of the 16
payloads; intervals are 95% bootstrap intervals over seeds, and differences are paired by seed.

![Falls, walking and energy under payloads, equal training budget](results/humanoid_1m/payload_robustness.png)

| Payload (mass, offset) | Split | Falls, nominal | Falls, randomised | Falls, wide | Randomised − nominal | Wide − randomised |
|---|---|---|---|---|---|---|
| none | in range | 0% [0, 0] | 30% [4, 62] | 38% [16, 70] | +32 [0, +68] | +8 [−40, +60] |
| 5%, centred | in range | 80% [68, 90] | 18% [6, 34] | 14% [0, 38] | **−60 [−75, −45]** | −4 [−26, +20] |
| 5%, 0.2 m off-centre | held out | 90% [82, 98] | 24% [6, 46] | 10% [4, 16] | **−62 [−80, −43]** | −14 [−30, 0] |
| 10%, centred | in range | 92% [77, 100] | 52% [22, 80] | 18% [12, 24] | −27 [−57, +5] | −34 [−62, 0] |
| 10%, 0.1 m off-centre | in range | 98% [92, 100] | 54% [24, 82] | 8% [0, 20] | **−30 [−60, 0]** | **−46 [−76, −18]** |
| 15%, centred | in range | 100% | 66% [28, 98] | 32% [6, 62] | −18 [−45, 0] | −34 [−78, +10] |
| 20%, centred | held out | 100% | 76% [40, 100] | 46% [10, 82] | −8 [−23, 0] | −30 [−78, +18] |
| 30%, centred | held out | 100% | 100% | 60% [34, 86] | 0 | **−40 [−66, −14]** |
| 30%, 0.2 m off-centre | held out | 100% | 100% | 72% [56, 88] | 0 | **−28 [−44, −12]** |

All 16 cells, with walked rates, distances and cost of transport, are in `results/humanoid_1m/summary.json`.

**Findings (equal budget).**
1. **Trained to 1M steps, the nominal policy is perfectly steady on the unloaded robot**: no falls in 40 episodes
   across four seeds, and every episode walks at least 2 m. **But it is very fragile**: a load of 5% of body mass
   (about 2 kg) makes it fall in 80% of episodes, 90% when the load sits 0.2 m off-centre, and from 10% upwards it
   almost never walks 2 m.
2. **Payload randomisation removes most of that fragility at light loads**: falls drop by about 60 points at 5%,
   centred or 0.2 m off-centre (twice the largest offset seen in training).
3. **Randomisation now has a visible price on the unloaded robot.** With equal training, the randomised policy falls
   in 30% of unloaded episodes against 0% for nominal (difference +32 points, interval 0 to +68), and its cost of
   transport is higher in every paired seed: 1.36 times nominal on average (interval 1.09 to 1.83). Under the
   earlier, shorter nominal training this price was hidden, because those nominal policies also fell unloaded (20%).
4. **The wide range (0 to 30%) cuts falls further at 10% to 30% loads**, by 28 to 46 points against the standard
   range where the interval excludes zero, but no condition walks 2 m without falling above 15% of body mass: under
   heavy loads the wide policy mostly stays upright by barely moving.
5. **Seed-to-seed spread is large.** One wide seed falls in all ten unloaded episodes while another falls in one, and
   one randomised seed falls in nine of ten. Seeds 5 and 6 are running for all three conditions to narrow the
   intervals.

## Earlier results: Humanoid-v5 with unequal training (5 seeds)

These first runs gave nominal and randomised seeds 2 to 4 only 640k to 774k steps (CPU time budget), against 1M for
seeds 0 and 1 and all wide runs. They are kept for the record; the equal-budget results above replace them.

SAC was trained for up to 1M steps per run on Kaggle (seeds 0 and 1 on a T4 GPU reached 1M steps in about
3.5 hours each; seeds 2 to 4 on CPU stopped at their time budget after 640k to 774k steps). All ten policies walk on
the unloaded robot (final training returns 4,100 to 5,100), slowly: about 0.4 m/s. Each policy was then run for 10
episodes on each of the 16 payloads. Intervals are 95% bootstrap intervals over the five seeds.

![Falls, walking and energy under payloads](results/humanoid/payload_robustness.png)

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

### A wider training range under the unequal budget (Humanoid-v5, 5 seeds)

The `wide` policies were trained on payloads up to 30% of body mass and 0.20 m off-centre, so every payload in the
evaluation grid is inside their training range. All five runs reached 1M steps (final training returns 4,270 to
4,770).

| Payload (mass, offset) | Falls, randomised | Falls, wide | Difference | Walked, randomised | Walked, wide |
|---|---|---|---|---|---|
| none | 20% [4, 36] | 38% [16, 70] | +18 [−12, +60] | 80% [64, 96] | 62% [30, 84] |
| 5%, centred | 20% [4, 36] | 14% [0, 38] | −6 [−30, +18] | 80% [64, 96] | 84% [62, 98] |
| 10%, centred | 54% [34, 72] | 18% [12, 24] | **−36 [−50, −16]** | 40% [26, 58] | 42% [12, 72] |
| 15%, centred | 86% [62, 100] | 32% [6, 62] | **−54 [−88, −20]** | 6% [0, 18] | 14% [0, 38] |
| 20%, centred | 100% [100, 100] | 46% [10, 82] | **−54 [−90, −18]** | 0% | 0% |
| 30%, centred | 100% [100, 100] | 60% [34, 86] | **−40 [−66, −14]** | 0% | 0% |
| 30%, 0.2 m off-centre | 100% [100, 100] | 72% [56, 88] | **−28 [−44, −12]** | 0% | 0% |

**Findings.**
6. **The wider range cuts falls under heavy loads** by 28 to 66 points at 10% to 30% of body mass, including loads the
   standard range never saw.
7. **But it does not make the robot walk with them.** Its walked rate is not clearly better than the standard
   range's at any load, and above 15% no policy in any condition walks 2 m without falling. Under heavy loads the wide policy
   mostly stays upright by barely moving: at 20% load, 66% of its episodes without a fall cover less than 1 m; at
   30%, 98%. A lower fall rate alone would have overstated the benefit; this is why the walked rate is reported.
8. **Possible price on the unloaded robot.** Unloaded, the wide policy falls more often (38% against 20%) and walks
   less often (62% against 80%), but five seeds do not resolve it (the difference interval includes zero). Its cost of
   transport shows no clear change (ratio to randomised 0.85, interval 0.61 to 1.08).
9. **Caveat: unequal training.** The wide runs had the full 1M steps; the randomised and nominal runs for seeds 2 to 4
   had 640k to 774k. The equal-budget results at the top of this README remove that difference.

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
| `hpr-humanoid-rand1m-gpu-seed2`, `-seed3` | Humanoid-v5, randomised only, 1M steps | 2, 3 | GPU |
| `hpr-humanoid-rand1m-cpu-seed4` | Humanoid-v5, randomised only, 1M steps | 4 | CPU |
| `hpr-humanoid-nom1m-cpu-seed2`, `-seed3`, `-seed4` | Humanoid-v5, nominal only, 1M steps | 2, 3, 4 | CPU |
| `hpr-humanoid-nom1m-gpu-seed5`, `hpr-humanoid-rand1m-gpu-seed5` | Humanoid-v5, nominal or randomised, 1M steps | 5 | GPU |
| `hpr-humanoid-wide-cpu-seed5` | Humanoid-v5, wide range, 1M steps | 5 | CPU |
| `hpr-humanoid-nom1m-cpu-seed6`, `hpr-humanoid-rand1m-cpu-seed6`, `hpr-humanoid-wide-cpu-seed6` | Humanoid-v5, each condition, 1M steps | 6 | CPU |

Each run has a wall-clock budget; the number of training steps actually reached is recorded in `train_*.json`.
`bash tools/launch_kaggle.sh <name> ...` pushes only the named notebooks. `python -m hpr.report results/humanoid`
rebuilds the summary and figure from the evaluation CSVs (`results/humanoid_1m` for the equal-budget set).

## Limitations

- Simulation only. MuJoCo's humanoid is a simplified model without real actuator limits, battery or foot sensors;
  no physical robot was used.
- The payload is a rigid change of torso mass and centre of mass, not a separate object that can swing or slip.
- SAC with default hyperparameters and 1M steps per policy. Other algorithms or longer training may behave differently. Nominal has four equal-budget seeds until seed 2 is collected.
  stopped before 1M steps (equal-budget runs pending). Other algorithms or longer training may behave differently.
- The 2 m threshold for "walked" is a choice; the per-episode distances are in the evaluation CSVs for other cut-offs.
- Ten episodes per seed and payload, five seeds: differences under about 20 points in fall rate are not resolved.

## Licence

MIT. See [LICENSE](LICENSE).

## Authors

**Muzammal Hussain** — Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: 0009-0001-2570-5686).
