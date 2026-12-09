"""Place the Sharpie into the spare SO-101 base socket with damped-Jacobian IK.

Headless: .venv/bin/python scripts/ik_place_marker.py
Animated on macOS: .venv/bin/mjpython scripts/ik_place_marker.py --view
"""

import argparse
from pick_and_place import PickAndPlace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="show the MuJoCo viewer")
    args = parser.parse_args()
    task = PickAndPlace()
    if args.view:
        import mujoco.viewer

        with mujoco.viewer.launch_passive(task.model, task.data) as viewer:
            task.viewer = viewer
            task.run(marker_only=True)
    else:
        task.run(marker_only=True)


if __name__ == "__main__":
    main()
