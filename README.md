# COGS188 Project template
Fork this repo.

Once you do it is is your repo. You are free to manage the repo as you see fit, edit this README, add data files, add scripts, etc. 

Also, you are free and encouraged to share this project after the course and to add it to your portfolio. Just be sure to fork it to your GitHub at the end of the quarter!

## SGS pen cap simulation

The MuJoCo scene is in `envs/pen_cap_scene.xml`. It references the SO-101 robot
model in `robots/so101_arm/`, marker and cap meshes in `assets/`, and a
stationary copy of the SO-101 base in place of the printed holder. The arm and
spare base sit at the table's `y=+0.40 m` edge, with about 15 mm of each base
overhanging it for clamps. The marker target is the small opening in the spare
base at `(0.098, 0.36)`. The Sharpie's lower end tapers before it enters the
small opening in the base. The collision model uses stepped widths for this
taper and an eight-wall approximation of the base opening. The marker rests
above the rim with only its narrow end inserted, matching the physical fit you
confirmed. The exact seated height and contact stiffness remain approximate.
The original calibrated robot XML is preserved; the camera variant adds the
public SO-101 wrist mount and lens camera. Camera mount sources and license are
noted in `robots/so101_arm/so101_new_calib_wrist_camera.xml`.

From the repository root, install dependencies and open the scene:

```bash
uv sync
uv run scripts/view_scene.py
```

To run the marker placement IK demonstration headlessly:

```bash
uv run python scripts/ik_place_marker.py
```

To place the marker and then put the cap on it:

```bash
uv run python scripts/pick_and_place.py
```

On macOS, use MuJoCo's `mjpython` for the animated viewer:

```bash
uv run mjpython scripts/ik_place_marker.py --view
```

For the animated marker-and-cap sequence, run:

```bash
uv run mjpython scripts/pick_and_place.py --view
```

To save overhead and wrist camera previews:

```bash
uv run scripts/render_cameras.py
```

The preview script uses a cap approach pose for the wrist view; it does not
change the scene's default reset pose. The overhead camera placement and exact
physical wrist camera model still need comparison with the real setup.

## PPO + SGS cap-placement policy
Trains a simulated SO-101 arm to put a marker in a holder and cap it. **PPO** learns which joint targets to send and **SGS** gives the policy feedback about how well each action advances the current stage. There are two different starts: *tabletop* = the robot has to place the marker in the holder first, and *holder* = pen starts in the holder, so all robot has to do is cap it.

### Training PPO + SGS
Run this command to train the model (full training = 500 updates and 4,096 steps with mixed tabletop vs holder starts)

```bash
uv run python src/ppo_sgs.py --train --marker-start mixed
```

### Testing PPO + SGS

```bash
uv run python src/ppo_sgs.py --evaluate outputs/ppo_sgs/latest.pt --marker-start table --episodes 20
```

Optionally, you can test the algorithm with a small smoke test that only runs 2 short updates to verify the simulation, training process, and checkpoint saving works:

```bash
uv run python src/ppo_sgs.py --train --marker-start table --updates 2 --rollout-steps 640
```
## PPO baseline

Train the PPO baseline on the same simulation:

```bash
uv run python src/ppo.py --train --marker-start mixed
```

Check that the environment loads:

```bash
uv run python src/ppo.py --check-scene
```

Run the deterministic PPO helper check with:

```bash
python3 scripts/evaluate_ppo.py
```

The reproducible JSON report is saved to
`results/ppo/ppo_smoke_results.json`. It checks PPO calculations, not task
success or a trained robot policy.
