# cookie

NOSE-BOT: a 3D-printed robot head that finds the source of a smell, and a
reinforcement-learning policy that steers it, trained in a MuJoCo simulation.

| Trained policy in simulation | Printed-part CAD |
|---|---|
| ![Policy turning the head toward the odour source](media/policy_demo.gif) | ![NOSE-BOT assembly](cad/assembly/NOSEBOT_Assembly_preview.png) |

*Left: one 16 s episode on the steady plume. The head starts 83 deg off the
source (orange) and settles within a few degrees. The simulated head is a
simplified stand-in for the CAD on the right.*

## Status

- **CAD:** all seven printed parts are modelled (nTop). Files are in `cad/`.
- **Simulation:** a PPO policy is trained and evaluated. Code is in `sim/`.
- **Hardware:** not printed or assembled yet. Every result below is a simulation result.
- **Head redesign pending:** the simulation uses two gas sensors, one per nostril.
  The CAD in this repository is the earlier single-sensor head, so the policy
  cannot run on it as drawn. The head will be redesigned for two sensors.
  See [Limitations](#limitations).

## Result

Mean pointing error over the last 5 s of each 40 s episode. Source placed at
-60 to +60 deg in 15 deg steps, 10 trials each (90 episodes per plume).
Learned policy: mean ± spread over three training seeds.

| Plume | Hand-coded baseline | Learned (PPO) | Locked on (baseline / learned) | Time to lock (baseline / learned) |
|---|---|---|---|---|
| puff (steady) | 11.1 deg | **8.3 ± 0.3 deg** | 72% / 84% | 5.9 s / 2.2 s |
| filament (wandering, bursty) | 11.8 deg | **10.3 ± 0.8 deg** | 66% / 70% | 7.5 s / 8.0 s |
| gusty (long gaps) | 15.9 deg | 14.8 ± 2.0 deg | 58% / 54% | 9.8 s / 15.2 s |

- **Steady air:** the learned policy is more accurate and locks on almost three times faster.
- **Intermittent air:** a modest accuracy gain; all three seeds beat the baseline.
- **Gusty air:** no reliable difference in accuracy, and the learned policy is slower to lock on. This is the open problem.

"Locked on" means within 15 deg of the source for the final 5 s. The 15 deg
threshold matches the largest wind offset in the simulation, which is roughly
the accuracy floor for any controller.

The three trained policies are in `sim/runs/` and their result tables in
`sim/results/`. Running `evaluate.py` on each policy reproduces these numbers
exactly.

## The task

- **Body:** one pan joint, two nostrils on either side of a septum.
- **Senses:** two slow gas sensors (MQ2-style) and the head angle.
- **Action:** change the servo target by up to 5 deg, ten times a second.
- **Goal:** point at the odour source.
- **Baseline:** turn toward whichever nostril reads stronger, with a tuned gain.

The policy is a small MLP (two hidden layers of 64 units) trained with PPO from
Stable-Baselines3 for 3 million steps. Every training episode randomises the
source position and strength, wind, sensor speed, sensor gain, drift, noise,
nostril geometry and servo response (domain randomisation).

| Plume | Role | Description |
|---|---|---|
| train | training only | puffs with random wind wander and on/off release |
| puff | test | steady wind, continuous release |
| filament | test, never trained on | thin wisps, wandering wind, bursty release |
| gusty | test, never trained on | wider wander, source off twice as long as on |

## How the result was reached

Each row is one change, evaluated the same way. Baseline numbers change between
rows 2 and 3 because the simulated sensors themselves changed.

| Step | Change | puff (learned / baseline) | filament | gusty |
|---|---|---|---|---|
| 1 | First policy, trained on steady wind only | 13.7 / 14.7 | 18.2 / 16.5 | not tested |
| 2 | Added wind wander and bursts to training | 14.8 / 14.7 | 18.9 / 16.5 | 21.5 / 19.7 |
| 3 | Matched the two sensors (gain mismatch 25% -> 5%) | 10.6 / 11.1 | 13.8 / 11.8 | 16.3 / 15.9 |
| 4 | Longer memory (6 s -> 12 s of history), 3 seeds | 8.3 / 11.1 | 10.3 / 11.8 | 14.8 / 15.9 |

1. **The first policy was fast but not more accurate** than the baseline, and worse on the unseen plume.
2. **Training on messier wind did not help.** The guess that the policy simply had not seen wander and bursts was wrong.
3. **Sensor mismatch was the main error source.** Most of the error was a steady pointing offset in both controllers. An ablation (40 episodes) with perfectly matched sensors cut the error on the steady plume from 12.9 to 6.1 deg (learned) and 14.4 to 10.8 deg (baseline). Wind offset mattered much less.
4. **Longer memory closed the gap on intermittent plumes.** With 6 s of history the policy lost the source during gaps; with 12 s it matches or beats the baseline. Steps 1 to 3 are single training runs; step 4 is three seeds.

The code in `sim/` is the step 4 configuration.

## Limitations

- **Simulation only.** Nothing has run on a real robot.
- **The CAD does not match the simulation yet.** The policy finds direction by
  comparing two sensors. The head in `cad/` has a single sensor in a chamber
  fed by both nostrils. The decision is to redesign the head for two sensors:
  separate sealed air paths, nostrils spaced wider and angled outward. That
  redesign has not been done.
- **The simulated head is a simplified stand-in,** not the geometry in `cad/`.
- **Sensor numbers are placeholders** (response 2-10 s, recovery 10-60 s, noise, drift), randomised widely but not measured.
- **Nostril directivity is assumed.** Each nostril is modelled as a directional inlet that picks up odour arriving from in front of it. All direction information comes from this assumption.
- **The plume is a 2-D Gaussian-puff model,** not CFD and not validated against measurements.
- **Wind is assumed to blow roughly from the source toward the head** (within 15 deg).
- **Gusty-plume results vary by 2 deg between seeds,** more than the gap to the baseline.

## Run it

    cd sim
    pip install -r requirements.txt

    python evaluate.py --policy runs/policy_mem.zip --trials 10
    python view.py --policy runs/policy_mem.zip --plume filament
    python view.py --baseline --plume filament
    python train.py --seed 3 --out runs/my_policy   # about 25 minutes, 3 M steps

On macOS use `mjpython view.py`. Run all commands from the `sim` folder.

Trained policies:

| File | Trained with |
|---|---|
| `runs/policy_mem.zip`, `policy_mem_s1.zip`, `policy_mem_s2.zip` | current settings (step 4), seeds 0, 1, 2 |
| `runs/earlier/policy_cal.zip` | step 3: matched sensors, 6 s memory |
| `runs/earlier/policy_v2.zip` | step 2 |
| `runs/earlier/policy_v1.zip` | step 1 |

The policies in `runs/earlier/` need `HIST_LEN, HIST_STRIDE = 12, 5` in
`nosebot/env.py` to load. Steps 1 and 2 also used `gain=(0.8, 1.25)`.

Result files in `results/`: `eval_calibrated` (step 3) and `eval_mem`,
`eval_mem_s1`, `eval_mem_s2` (step 4, seeds 0, 1, 2), each as CSV and plot.

## Repository layout

| Path | Purpose |
|---|---|
| `sim/nosebot/head.xml` | MuJoCo model: pan hinge, servo, two nostril sites |
| `sim/nosebot/plume.py` | puff and filament plume models |
| `sim/nosebot/sensor.py` | directional nostril inlet and gas-sensor model |
| `sim/nosebot/env.py` | Gymnasium environment and all randomisation ranges (`RANGES`) |
| `sim/nosebot/baseline.py` | hand-coded controller |
| `sim/train.py` | PPO training |
| `sim/evaluate.py` | learned vs baseline on the three test plumes |
| `sim/view.py` | live viewer with the plume drawn |
| `sim/runs/` | trained policies |
| `sim/results/` | evaluation tables and plots |
| `media/` | images for this README |
| `cad/parts/` | the seven printed parts as STL |
| `cad/assembly/` | the full assembly as STL, 3MF and GLB |

See [`cad/README.md`](cad/README.md) for the part list and dimensions.

## Interface for the real robot

- Loop rate: 10 Hz.
- **Observation (73 floats):** left reading x24, right reading x24, head angle x24 (one sample every 0.5 s, oldest first, 12 s in total), then the previous action. Readings are baseline-subtracted; angle is divided by 95 deg.
- **Action (1 float in [-1, 1]):** change the servo target by action x 5 deg.

## Next steps

1. Redesign the head shell and sensor chamber for two sensors.
2. Replace the stand-in head in the simulation with that geometry and retrain.
3. Print and assemble the head; measure the sensor's step response.
4. Run the policy on the ESP32 and compare real against simulated performance.
5. Gusty plume: train with long odour gaps, or try a recurrent policy.
