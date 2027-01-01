# Humanoid Payload Robustness: Do Locomotion Policies Survive Symmetric and Asymmetric Payloads, and at What Energy Cost?

[![tests](https://github.com/MHKhan50/humanoid-payload-robustness/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/humanoid-payload-robustness/actions/workflows/tests.yml)

**Status: Humanoid has ten seeds for every condition (nominal, randomised, wide), every policy trained for the full 1M steps; Walker2d and Ant have seven seeds per condition at 300k steps, and Walker2d also at 1M steps with four nominal and five randomised seeds.**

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
  body mass, lateral offset -0.10 to +0.10 m, sampled every episode). SAC (stable-baselines3); 10 seeds for every Humanoid condition, 7 per condition for Walker2d and Ant.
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

Every policy here was trained for the full 1M SAC steps: seeds 0 and 1 from the first runs (GPU), seeds 2 to 4
re-run to 1M steps for nominal and randomised (the first CPU runs had stopped at 640k to 774k steps), and seeds 5
and 6 added later, then seeds 7 to 9 on CPU. Every condition has ten seeds (0 to 9).
Final training returns: nominal 4,840 to 5,640, randomised 4,500 to 5,040, wide 3,620 to 4,770. Each policy ran 10 episodes on each of the 16
payloads; intervals are 95% bootstrap intervals over seeds, and differences are paired by seed.

![Falls, walking and energy under payloads, equal training budget](results/humanoid_1m/payload_robustness.png)

| Payload (mass, offset) | Split | Falls, nominal | Falls, randomised | Falls, wide | Randomised − nominal | Wide − randomised |
|---|---|---|---|---|---|---|
| none | in range | 10% [2, 22] | 22% [9, 40] | 24% [9, 44] | +12 [−9, +35] | +2 [−21, +29] |
| 5%, centred | in range | 78% [62, 92] | 13% [4, 23] | 8% [0, 20] | **−65 [−83, −44]** | −5 [−17, +8] |
| 5%, 0.2 m off-centre | held out | 80% [68, 91] | 14% [4, 27] | 11% [4, 19] | **−66 [−79, −53]** | −3 [−15, +9] |
| 10%, centred | in range | 96% [90, 100] | 38% [16, 60] | 20% [9, 35] | **−58 [−83, −31]** | −18 [−47, +11] |
| 10%, 0.1 m off-centre | in range | 97% [94, 100] | 43% [23, 63] | 17% [3, 38] | **−54 [−74, −32]** | −26 [−52, +1] |
| 15%, centred | in range | 100% | 62% [39, 83] | 29% [9, 53] | **−38 [−60, −17]** | **−33 [−62, −5]** |
| 20%, centred | held out | 100% | 84% [64, 97] | 44% [20, 69] | **−16 [−36, −3]** | **−40 [−70, −10]** |
| 30%, centred | held out | 100% | 100% | 74% [56, 90] | 0 | **−26 [−44, −10]** |
| 30%, 0.2 m off-centre | held out | 100% | 100% | 79% [62, 93] | 0 | **−21 [−37, −7]** |

All 16 cells, with walked rates, distances and cost of transport, are in `results/humanoid_1m/summary.json`.

**Findings (equal budget).**
1. **Trained to 1M steps, the nominal policy is steady on the unloaded robot**: ten falls in 100 episodes across
   ten seeds, six of them from one seed (seed 9), and 90 of the 100 walk at least 2 m. **But it is very fragile**: a
   load of 5% of body mass (about 2 kg) makes it fall in 78% of episodes, 80% when the load sits 0.2 m off-centre,
   and from 10% upwards it never walks 2 m.
2. **Payload randomisation removes most of that fragility at light loads**: falls drop by 65 to 81 points at 5%,
   centred or off-centre (up to twice the largest offset seen in training), by 50 to 58 points at 10%, and by 14 to
   38 points at 15 to 20%, where the interval excludes zero in five of the six cells (at 20%, 0.2 m off-centre, its
   upper end touches zero).
3. **Neither price of randomisation on the unloaded robot is resolved.** The randomised policy falls in 22% of
   unloaded episodes against 10% for nominal (difference +12 points, interval −9 to +35). With nine seeds this
   difference looked clear (+19, interval +2 to +40); seed 9, where the nominal policy falls in six of ten unloaded
   episodes, shows it was not. Its cost of transport is 1.15 times nominal on average, but the interval (0.91 to 1.43)
   includes no change: it is higher in seven paired seeds and lower in three.
4. **The wide range (0 to 30%) cuts falls further at 15% to 30% loads**, by 21 to 41 points against the standard
   range, with every interval excluding zero. At 10% it is lower too (18 to 26 points), but those intervals now
   include zero. No condition walks 2 m in more than 45% of episodes at 10% or more, and none walks 2 m at 30%:
   under heavy loads the wide policy mostly stays upright by barely moving.
5. **Seed-to-seed spread is large.** One wide seed falls in all ten unloaded episodes while another falls in none,
   one randomised seed falls in nine of ten, and one nominal seed in six of ten. Ten seeds per condition narrow the
   intervals but do not remove the spread.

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

## Results: Walker2d-v5 and Ant-v5 (300k steps, 7 seeds)

The first Walker2d and Ant runs showed identical results for every offset: MuJoCo compiles the torso of these two
models with its inertial frame equal to the body frame and then ignores the inertial position, so the offset never
reached the simulation. The payload model now clears that flag, a test checks that the simulated centre of mass
moves for all three robots, and both robots were trained again. Seeds 0 to 2 had a 93-minute CPU budget and reached
284k to 294k of their 300k steps; seeds 3 to 6 ran the full 300k. These policies are much less trained than the
Humanoid ones; read the results as a first comparison, not a final one. For the planar Walker2d the offset is fore-aft.

![Walker2d-v5: falls, walking and energy under payloads](results/walker2d/payload_robustness.png)

| Walker2d payload (mass, offset) | Split | Falls, nominal | Falls, randomised | Randomised − nominal |
|---|---|---|---|---|
| none | in range | 54% [29, 80] | 9% [3, 14] | **−46 [−69, −24]** |
| 5%, centred | in range | 76% [63, 89] | 20% [4, 39] | **−56 [−73, −31]** |
| 5%, 0.2 m off-centre | held out | 83% [63, 97] | 24% [9, 40] | **−59 [−80, −39]** |
| 10%, centred | in range | 89% [66, 100] | 33% [16, 49] | **−56 [−74, −39]** |
| 10%, 0.1 m off-centre | in range | 87% [61, 100] | 47% [27, 67] | **−40 [−57, −23]** |
| 15%, centred | in range | 90% [70, 100] | 64% [41, 86] | **−26 [−40, −11]** |
| 20%, centred | held out | 94% [83, 100] | 81% [53, 100] | −13 [−30, 0] |
| 30%, centred | held out | 99% [96, 100] | 84% [61, 100] | −14 [−34, 0] |

![Ant-v5: falls, walking and energy under payloads](results/ant/payload_robustness.png)

| Ant payload (mass, offset) | Split | Falls, nominal | Falls, randomised | Randomised − nominal |
|---|---|---|---|---|
| none | in range | 30% [24, 36] | 46% [27, 64] | +16 [−4, +34] |
| 5%, centred | in range | 44% [29, 61] | 37% [27, 47] | −7 [−19, +4] |
| 10%, centred | in range | 34% [26, 44] | 39% [27, 49] | +4 [−4, +13] |
| 10%, 0.2 m off-centre | held out | 34% [20, 44] | 40% [24, 57] | +6 [−9, +19] |
| 15%, centred | in range | 40% [21, 59] | 34% [16, 54] | −6 [−33, +19] |
| 20%, centred | held out | 51% [39, 61] | 40% [23, 57] | −11 [−30, +11] |
| 30%, centred | held out | 44% [33, 54] | 40% [27, 51] | −4 [−21, +9] |
| 30%, 0.2 m off-centre | held out | 46% [31, 60] | 39% [24, 53] | −7 [−29, +13] |

All cells are in `results/walker2d/summary.json` and `results/ant/summary.json`.

**Walker2d at 1M steps: does the effect survive longer training?** The 300k-step Walker2d runs leave open whether
the nominal policy is fragile because it never saw a payload or only because it was undertrained. So Walker2d was
trained again for 1M steps: four nominal seeds (0 to 3, all 1M steps, final training returns 4,270 to 4,420) and five
randomised seeds (0 to 4, final returns 3,740 to 4,640). Randomised seed 0 reached 1M steps; seeds 1 to 4 shared
Kaggle sessions two at a time and stopped at their time budget after 905k to 947k steps. The randomised policies
therefore had slightly less training, which works against them, not for them. Falls, with 95% bootstrap intervals
over seeds (differences paired by seed):

| Walker2d payload, 1M steps | Split | Nominal fall | Randomised fall | Randomised − nominal |
|---|---|---|---|---|
| none | in range | 2% [0, 8] | 0% | −2 [−8, 0] |
| 5%, centred | in range | 12% [2, 25] | 2% [0, 6] | −10 [−22, 0] |
| 5%, 0.2 m off-centre | held out | 18% [0, 38] | 2% [0, 6] | −15 [−30, 0] |
| 10%, centred | in range | 32% [20, 45] | 4% [0, 8] | **−28 [−40, −15]** |
| 10%, 0.1 m off-centre | in range | 75% [60, 90] | 6% [0, 14] | **−68 [−85, −50]** |
| 10%, 0.2 m off-centre | held out | 98% [92, 100] | 22% [0, 58] | **−70 [−95, −30]** |
| 15%, centred | in range | 100% | 22% [6, 46] | **−75 [−95, −45]** |
| 15%, 0.1 m off-centre | in range | 100% | 30% [8, 66] | **−68 [−95, −22]** |
| 20%, centred | held out | 100% | 52% [20, 84] | **−57 [−90, −18]** |
| 30%, centred | held out | 100% | 78% [54, 96] | **−27 [−57, −5]** |
| 30%, 0.2 m off-centre | held out | 100% | 100% | 0 |

With 1M steps the nominal Walker2d is steady unloaded (2% falls) and at 5% (8 to 18%), so most of its fragility at
300k steps was short training. From 10% upwards the gap is large and resolved: the nominal policy falls in 32% to
100% of episodes, the randomised one in 4% to 78%, a cut of 27 to 75 points in nine of the eleven cells from 10% to
30%. All 16 cells are in `results/walker2d_1m/summary.json`.

![Walker2d at 1M steps: falls, walking and energy under payloads](results/walker2d_1m/payload_robustness.png)

Four nominal and five randomised seeds is fewer than the Humanoid's ten, so the intervals are wide.

**Findings (Walker2d and Ant).**
1. **At 300k steps, randomisation makes Walker2d far more robust**: falls drop by 40 to 66 points in every in-range
   cell up to 10% and by 26 points at 15% centred, and the off-centre load still hurts (at 10%: 47% falls with a
   0.1 m offset against 33% centred, 73% with the held-out 0.2 m offset).
2. **But much of the nominal Walker2d's fragility at 300k steps is short training, not missing randomisation.**
   Unloaded, the nominal policies fall in 54% of episodes (randomised 9%), and the seeds with the lowest training
   returns fall most. Trained to 1M steps (four nominal, five randomised seeds, above), the nominal policies fall in
   only 2% of unloaded and 8 to 18% of 5% episodes. **From 10% upwards randomisation still matters a great deal**:
   falls drop by 27 to 75 points in nine of the eleven cells from 10% to 30%, every interval excluding zero. So for
   Walker2d too the payload effect is real once training is long enough; only the light-load part was a training
   artefact.
3. **The quadruped Ant shows no payload effect.** Its fall rate stays between about 30% and 60% for every load up to
   30% of body mass, for both conditions, and none of the 16 differences is resolved with seven seeds (the one cell
   that looked resolved with five seeds no longer is). Within these three robots, the sensitivity to payloads is a
   problem of two-legged balance, not of legged locomotion in general. The Ant's falls here are mostly the episode
   ending because the body flips or leaves the healthy height range, which happens with or without a load at this
   training length.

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
| `hpr-humanoid-nom1m-cpu-seed7`, `hpr-humanoid-rand1m-cpu-seed7`, `hpr-humanoid-wide-cpu-seed7` | Humanoid-v5, each condition, 1M steps | 7 | CPU |
| `hpr-humanoid-nom1m-cpu-seed8`, `hpr-humanoid-rand1m-cpu-seed8` | Humanoid-v5, nominal or randomised, 1M steps | 8 | CPU |
| `hpr-walker2d-cpu-seed3`, `-seed4`, `hpr-ant-cpu-seed3`, `-seed4` | Walker2d-v5 or Ant-v5, 300k steps | 3, 4 | CPU |
| `hpr-walker2d-cpu-seed5`, `-seed6`, `hpr-ant-cpu-seed5`, `-seed6` | Walker2d-v5 or Ant-v5, 300k steps | 5, 6 | CPU |
| `hpr-walker2d-nom1m-cpu-seed0` | Walker2d-v5, nominal only, 1M steps | 0 | CPU |
| `hpr-humanoid-wide-cpu-seed8` | Humanoid-v5, wide range, 1M steps | 8 | CPU |
| `hpr-humanoid-nom1m-cpu-seed9`, `hpr-humanoid-rand1m-cpu-seed9`, `hpr-humanoid-wide-cpu-seed9` | Humanoid-v5, each condition, 1M steps | 9 | CPU |
| `hpr-walker2d-rand1m-cpu-seed0` | Walker2d-v5, randomised only, 1M steps | 0 | CPU |
| `hpr-walker2d-rand1m-cpu-seeds1-2`, `-seeds3-4` | Walker2d-v5, randomised only, 1M steps, two seeds per session | 1 to 4 | CPU |
| `hpr-walker2d-nom1m-cpu-seed1`, `-seed2`, `-seed3` | Walker2d-v5, nominal only, 1M steps | 1, 2, 3 | CPU |
| `hpr-walker2d-nom1m-cpu-seed4`, `hpr-walker2d-rand1m-cpu-seed1` to `-seed4` | Walker2d-v5, one run per session so every policy reaches 1M steps | 1 to 4 | CPU |

Each run has a wall-clock budget; the number of training steps actually reached is recorded in `train_*.json`.
`bash tools/launch_kaggle.sh <name> ...` pushes only the named notebooks. `python -m hpr.report results/humanoid`
rebuilds the summary and figure from the evaluation CSVs (`results/humanoid_1m` for the equal-budget set).

## Limitations

- Simulation only. MuJoCo's humanoid is a simplified model without real actuator limits, battery or foot sensors;
  no physical robot was used.
- The payload is a rigid change of torso mass and centre of mass, not a separate object that can swing or slip.
- SAC with default hyperparameters and 1M steps per Humanoid policy; Walker2d and Ant had only 284k to 300k steps
  each, seven seeds; the 1M-step Walker2d set has four nominal and five randomised seeds, and randomised seeds 1 to 4
  stopped at 905k to 947k steps. Other algorithms or longer training may behave differently.
- The 2 m threshold for "walked" is a choice; the per-episode distances are in the evaluation CSVs for other cut-offs.
- Ten episodes per seed and payload, seven to ten seeds: differences under about 15 points in fall rate are not resolved.

## Licence

MIT. See [LICENSE](LICENSE).

## Authors

**Muzammal Hussain** — Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: 0009-0001-2570-5686).
