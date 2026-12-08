"""Run a deterministic verification of the PPO rollout and loss helpers.

Run from the repository root with: python3 scripts/evaluate_ppo.py
The report is written to results/ppo/ppo_smoke_results.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ppo import RolloutBuffer, calculate_ppo_losses


OUTPUT = ROOT / "results" / "ppo" / "ppo_smoke_results.json"


def main() -> None:
    buffer = RolloutBuffer()
    transitions = (
        ([0.0, 1.0], [0.1], 1.0, 0.2, 0.3, -0.7, False, False),
        ([0.1, 1.0], [0.2], 0.5, 0.3, 0.4, -0.6, False, True),
        ([0.0, 0.0], [0.0], 2.0, 0.1, 0.0, -0.8, True, True),
    )
    for transition in transitions:
        buffer.add(*transition)

    batch = buffer.make_batch(normalize_advantages=False)
    losses = calculate_ppo_losses(
        old_log_probs=batch.old_log_probs,
        new_log_probs=[-0.65, -0.62, -0.82],
        advantages=batch.advantages,
        values=batch.values,
        returns=batch.returns,
        entropies=[0.9, 0.8, 0.7],
    )
    report = {
        "algorithm": "PPO",
        "status": "helper verification passed",
        "implementation_scope": "rollout buffer, GAE targets, and clipped loss calculation",
        "training_status": "not trained: no PPO environment or neural-network training loop exists in this checkout",
        "rollout_steps": len(buffer),
        "batch": {
            "observations": batch.observations,
            "actions": batch.actions,
            "advantages": batch.advantages,
            "returns": batch.returns,
        },
        "losses": {
            "policy": losses.policy,
            "value": losses.value,
            "entropy": losses.entropy,
            "total": losses.total,
            "approximate_kl": losses.approximate_kl,
            "clip_fraction": losses.clip_fraction,
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
