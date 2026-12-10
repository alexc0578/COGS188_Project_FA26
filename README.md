# SO-101 Marker Placement and Capping

COGS 188 comparison of PPO, PPO with success-guided sampling, and TD-MPC2 on
marker placement and capping in MuJoCo. The policy uses simulated joint and object-state estimates. [Experiment log](#experiment-log)

## SGS pen cap simulation

The MuJoCo scene is in `envs/pen_cap_scene.xml`. It references the SO-101 robot
model in `robots/so101_arm/`, marker and cap meshes in `assets/`, and a
stationary copy of the SO-101 base in place of the printed holder. The arm sits at the bottom-right table edge at `(0.40, -0.36)` m, facing
into the table. The eagle-eye camera sits directly to its left at
`(0.26, -0.36)`, 17 inches above the tabletop, angled toward the objects.
The holder, cap, and marker lie left to right on `y=-0.106` m, 10 inches
in front of the robot mount, with approximately 3-inch clear gaps.
The robot is centered between the cap and marker. The marker tip points
away from the robot; the cap lies flat with its opening toward the robot.
The marker target is the small opening in the holder at `(0.23, -0.09975)`.
The Sharpie's lower end tapers before it enters the
small opening in the base. The collision model uses stepped widths for this
taper and an eight-wall approximation of the base opening. Only the narrow
end enters the socket. The seated height and contact stiffness are approximate.
The table-to-barrel contact includes rolling resistance to keep small bumps
from sending the marker off the table. This coefficient was tuned in simulation.
The simulated wrist and eagle-eye views use pinhole projections. The wrist
view renders at 1280×720 with a 102° horizontal field of view. The eagle-eye
view renders at 1920×1080 with a 78° vertical field of view.

From the repository root, install dependencies and open the scene:

```bash
uv sync
uv run scripts/view_scene.py
```

Run the IK sequence for the current layout (pick up the marker, insert it
into the rotated holder, then pick up and place the cap):

```bash
uv run python scripts/ik_task.py --view
```

Run without a viewer, or stop after placing the marker:

```bash
uv run python scripts/ik_task.py
uv run python scripts/ik_task.py --view --marker-only
```

On macOS, use `uv run mjpython scripts/ik_task.py --view`.
Targets use the scene's object poses and holder rotation. Objects are moved
by gripper contacts; the script checks grasps and final seating and raises
an error if the sequence fails. The IK selects the upright wrist-camera
branch, checks intermediate joint poses before moving, and checks the actual
camera orientation throughout execution. Image up follows the table's +Y
(toward the far edge), so the view can tilt without flipping upside down.
The arm starts lowered behind the objects with its servo targets already
matching the starting joints. A clearance lift keeps the camera mount away from the seated marker before
approaching the cap.

To save eagle-eye and wrist previews during the IK demonstration on macOS:

```bash
uv run mjpython scripts/render_cameras.py
```

The eagle-eye image is captured after cap lift, when the marker and base are
visible; the wrist image is captured after capping. The files are written to
`outputs/camera_previews/eagle_eye.png` and `outputs/camera_previews/robot_wrist_camera.png`.

## Shared PPO, PPO + SGS, and TD-MPC2 training

All three methods use the same scene, 42-element camera/encoder observation, six joint
position targets, dense reward, 25 Hz controller, demonstrations, and fixed
full-task evaluation starts. PPO + SGS means **success-guided sampling**: it
adapts reset probabilities across five snapshots of the successful IK sequence.
The baseline samples those same starts with fixed probabilities. SGS does not
change rewards or add observations. Every algorithm gets 300 behavior-cloning
updates from the same dataset. TD-MPC2 additionally pretrains its world model on
those transitions; this cost is included in its training budget.

Record the MuJoCo IK demonstrations:

```bash
uv sync --locked
uv run python scripts/generate_demos.py
```

Run a small local check of all three methods:

```bash
uv run python scripts/train_all.py --smoke
```

For GPU training on this machine (requires a working NVIDIA driver):

```bash
uv run python scripts/train_all.py --backend warp --device cuda:0 --seconds 600
```

### Antioch

The cloud launcher starts one independent RTX PRO 6000 session per algorithm,
up to three concurrently. The container uses the locked dependencies; source,
scene, and robot assets sync before execution. Demonstrations are copied
explicitly. Workspace-local hidden files and generated outputs are excluded from sync.

Use an existing Antioch CLI login or supply a token in the process environment.
To enter it without including its value in shell history:

```bash
read -rsp "Antioch token: " ANTIOCH_TOKEN
export ANTIOCH_TOKEN
```

Validate GPU execution first, then run ten-minute training budgets:

```bash
uv run python scripts/train_all.py --cloud --smoke
uv run python scripts/train_all.py --cloud --seconds 600
```

For the motion-planner comparison, all three policies learn bounded joint
corrections around the same IK trajectory. SGS still changes the training start
distribution. The IK controller adjusts pickup and placement targets from
the estimated object positions. Checkpoints include the trajectory, and each
run also scores the IK reference with zero policy correction on the evaluation
starts. Run the two-hour comparison with a GPU check on each session:

```bash
uv run python scripts/train_all.py --cloud --ik-planner --preflight --seconds 7200
```

The planner policies receive the 42 sensor values plus six nominal joint
targets and one trajectory progress value. This action interface requires its
own checkpoints. To resume a single cloud run, add `--algorithm`, `--resume`,
and the additional training time in `--seconds`.

All three trainers use the same progress reward and a small per-step cost.
Training requires demonstrations recorded with the current reward version.
The launcher refreshes outdated demonstrations. Resuming also requires a
checkpoint from the current reward version.

Use `--algorithm ppo`, `--algorithm ppo_sgs`, or `--algorithm tdmpc2` to select a
single method; `--parallel 1` runs cloud jobs sequentially. Repeat with
`--seed 8` and `--seed 9` for additional independent trials. `--dry-run` prints
the training commands without provisioning compute.

Initial container building, GPU allocation and Warp compilation are setup costs,
reported separately from training. Evaluation is also timed separately. Budgets
are checked between updates, so an update already in progress can finish after
the requested duration. A smoke run verifies execution, not learned task success.

Cloud results download under `outputs/antioch/<timestamp>/`, including each
checkpoint, JSONL training metrics, `evaluation.json`, and `comparison.json`.
Sessions are released after downloading results. If a download fails, the
launcher prints the session ID and keeps it available for recovery until its
30-minute idle timeout. Download results before manually releasing that session:

```bash
uv run antioch service cp --session SESSION_ID sim:/workspace/project/outputs ./recovered_outputs
uv run antioch session release SESSION_ID
```

### Individual runs, evaluation and resume

The three entry points accept the same flags:

```bash
uv run python src/ppo.py --seconds 600
uv run python src/ppo_sgs.py --seconds 600
uv run python src/tdmpc2.py --seconds 600
```

For CPU checks add `--backend cpu --device cpu --num-envs 2`. Defaults are 512
parallel worlds for PPO and 16 for TD-MPC2. Checkpoints record the scene and
demonstration hashes, optimizer state, SGS statistics and random-number state;
TD-MPC2 also saves replay. Resume starts fresh episodes while retaining learned
parameters and sampling statistics:

```bash
uv run python src/ppo.py --resume outputs/ppo/seed_7/latest.pt --seconds 600
uv run python src/ppo.py --evaluate outputs/ppo/seed_7/latest.pt --backend cpu --device cpu --episodes 20
```

Evaluation always uses full-task starts with fixed seed 10007 and the same small
position jitter. Training can start from later IK snapshots; these easier starts
are never counted as full-task evaluation. Scene changes require regenerating
demonstrations and starting new checkpoints.

The TD-MPC2 implementation is a compact, project-specific implementation of
[Hansen et al., ICLR 2024](https://arxiv.org/abs/2310.16828), rather than a copy of
the official code. It includes SimNorm latent states, a distributional reward
model, five distributional Q heads, latent consistency learning, a stochastic
policy prior, and MPPI planning. It uses a smaller 128-dimensional latent space,
fixed entropy coefficient, an EMA target encoder, and no multitask support.
Results should be identified as this project's implementation, not reproduction
of the paper's reported benchmarks.


## Experiment log

Each row is a two-hour Antioch run per algorithm with training seed 7, the
shared IK reference, and 20 full tabletop starts with evaluation seed 10007.
Success requires the released cap to remain seated on the marker in the holder.

| UTC run start | Change | PPO | PPO + SGS | TD-MPC2 | IK alone |
| --- | --- | ---: | ---: | ---: | ---: |
| 2026-12-09 16:26 | Shared IK reference with learned joint corrections | 0/20 | 0/20 | 14/20 | 20/20 |
| 2026-12-09 19:12 | Progress reward corrected to penalize stalling | 0/20 | 0/20 | 8/20 | 20/20 |
| 2026-12-09 22:08 | Higher friction at the finger-pad contacts on the marker barrel | 9/20 | 11/20 | 16/20 | 18–20/20 |

For the latest run, the two tangential friction coefficients at each
finger-pad contact on the marker barrel changed from `1.0 1.0` to `1.2 1.5`.
In a local simulation check, a 0.9 N axial load was applied for 0.8 seconds at
four recorded grasp poses. The marker stayed in the gripper in all four poses,
compared with one of four at the original friction. The coefficients were
tuned in simulation. Training used the same reward and controller as the
previous round, with demonstrations regenerated for the revised contact model.

Reports, checkpoints, and videos are kept in the ignored local `outputs/`
directory. [Shared IK run](outputs/antioch/20261209T162637Z/full_comparison.json),
[reward revision](outputs/antioch/20261209T191239Z/full_comparison.json),
[higher-friction run](outputs/antioch/20261209T220822Z/full_comparison.json).

## Simulation observation interface

The policy remains state based. Its input is observation version 2, with 42
values produced by the simulation’s `ObservationBuilder`:

| Values | Meaning |
| --- | --- |
| 0–5 | Calibrated joint encoder angles, normalized by joint limits |
| 6–11 | Filtered joint velocity estimated from encoder samples |
| 12–29 | Marker, cap, and holder-target positions relative to the FK gripper, plus directed object axes |
| 30–32 | Tracking confidence for those three estimates |
| 33–35 | Measurement age, normalized by the tracking timeout |
| 36–41 | Previous applied joint targets, normalized to [-1, 1] |

Positions use metres in `robot_mount` coordinates. The marker axis points toward
the butt; the cap axis points toward its closed end. Rotation about the pen/cap
axis is deliberately excluded. The holder target is the **marker body centre
when seated**, not the bottom of the holder. It is a calibrated fixture point.
No contact flags, phase labels, simulator object velocities, or camera pixels
enter the policy or critic. Simulator truth is used for rewards and success
checks only.

GPU training uses a camera measurement-error model: camera field of view, coarse
arm occlusion, dropout, 0–80 ms delay, encoder noise, calibration bias, filtered
pose estimates, and increased uncertainty with only one visible camera. These are configurable simulation parameters.
Tabletop starts independently vary each object by up to 1 cm and about 7 degrees
of yaw; later starts preserve the demonstration's grasp contacts.

A JSON sensor profile can override `SensorConfig` fields. Supply the same profile
when recording demonstrations and training, or pass it to `train_all.py`, which
regenerates incompatible demonstrations and copies the profile to cloud jobs:

```bash
uv run python scripts/train_all.py --cloud --seconds 600 --sensor-profile sensors.json
```

Tracking loss holds the measured joint pose. Otherwise the simulated controller limits joint-target rates (1 rad/s arm, 2 rad/s gripper).
Occluded objects can be predicted from an inferred grasp and encoder FK, with
confidence/age exposed to the policy. This is an estimate, not a contact sensor;
prolonged loss still causes a hold.

**Old 61-value checkpoints are incompatible and must be retrained.** Checkpoints
and demonstrations carry the observation version and sensor-profile hash.

### Simulated sensor replay

Run the observation and policy replay against a trained checkpoint:

```bash
uv run python scripts/replay_simulation.py --checkpoint outputs/antioch/20261209T220822Z/tdmpc2/tdmpc2/seed_7/latest.pt
```

For the optional rendered-image experiment, generate labelled MuJoCo views with
`scripts/train_perception.py --generate`, train with `scripts/train_perception.py`,
and pass `--detector outputs/perception/keypoints.pt` to the replay. In the
recorded rendered-image check, tracking was available on 0 of 25 steps.
