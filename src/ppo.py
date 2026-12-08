"""A beginner-friendly starting point for PPO in the marker-capping project.

Project goal
============
The robot should pick up a loose marker cap and push it onto a pen in MuJoCo.
This file is for the learning algorithm. A separate environment should describe
the arm, pen, cap, observations, actions, rewards, and what counts as success.

What PPO does, in simple terms
=============================
1. The policy (the actor) looks at what the robot can currently observe and
   chooses an action, such as moving the arm or operating the gripper.
2. The robot tries many actions in the simulator and saves what happened.
   This saved batch of tries is called a rollout.
3. The value function (the critic) guesses how much future reward each
   observation is worth.
4. PPO compares the actions it took with how good they turned out to be, then
   improves the policy carefully so it does not change too much at once.
5. The process repeats until the robot succeeds reliably.

Terms used below
================
- Reward: a score from the environment, for example for getting closer to
  aligning the cap with the pen.
- Value: the critic's guess of future reward from an observation.
- Advantage: whether an action worked better or worse than the critic expected.
- Return: the reward collected from a step onward, including an estimate of
  reward still to come.
- GAE: a way to combine immediate rewards and the critic's guesses into a
  less noisy estimate of advantage.

What is not decided yet
=======================
- Which MuJoCo environment and observation format the team will use.
- Whether actions control joint positions, joint speeds, or something else.
- How the gripper action is represented (it may be binary while arm actions
  are continuous).
- The reward details, episode length, and exact cap-seated success check.
- Which neural-network library and PPO settings the team will use.

Those choices should be agreed with the environment and SGS teammates before
connecting a full training loop. This module has rollout storage and pure
Python calculations for PPO's losses, but it does not yet have a neural
network, gradients, or an environment training loop.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, sqrt


def compute_gae(
	rewards: Sequence[float],
	values: Sequence[float],
	next_values: Sequence[float],
	terminated: Sequence[bool],
	episode_ends: Sequence[bool],
	gamma: float = 0.99,
	gae_lambda: float = 0.95,
) -> tuple[list[float], list[float]]:
	"""Calculate advantages and returns for one saved rollout.

	Each input has one item per action the robot took. ``values[i]`` is the
	critic's guess before action ``i``; ``next_values[i]`` is its guess for the
	observation right after that action, before any environment reset.

	``terminated[i]`` means the task truly ended, such as success or failure.
	``episode_ends[i]`` also includes time limits. At a time limit, we still
	use ``next_values[i]`` to estimate future reward, but we must not carry the
	next episode's advantage backward into this episode.

	Returns ``(advantages, returns)``. PPO uses advantages to judge actions;
	the critic learns to predict returns.
	"""
	item_count = len(rewards)
	input_lengths = (
		len(values),
		len(next_values),
		len(terminated),
		len(episode_ends),
	)
	if any(length != item_count for length in input_lengths):
		raise ValueError("All rollout inputs must have the same length")
	if not 0.0 <= gamma <= 1.0:
		raise ValueError("gamma must be between 0 and 1")
	if not 0.0 <= gae_lambda <= 1.0:
		raise ValueError("gae_lambda must be between 0 and 1")

	advantages = [0.0] * item_count
	next_advantage = 0.0

	for index in reversed(range(item_count)):
		# A true ending has no future value; a time limit can still bootstrap.
		bootstrap_mask = 0.0 if terminated[index] else 1.0
		delta = (
			rewards[index]
			+ gamma * next_values[index] * bootstrap_mask
			- values[index]
		)

		# Do not let advantage estimates cross into a newly reset episode.
		continuation_mask = 0.0 if episode_ends[index] else 1.0
		advantages[index] = (
			delta + gamma * gae_lambda * continuation_mask * next_advantage
		)
		next_advantage = advantages[index]

	returns = [advantage + value for advantage, value in zip(advantages, values)]
	return advantages, returns


@dataclass
class PPOBatch:
	"""One saved batch of tries, with the learning targets already calculated."""

	observations: list[list[float]]
	actions: list[list[float]]
	old_log_probs: list[float]
	values: list[float]
	advantages: list[float]
	returns: list[float]


class RolloutBuffer:
	"""Keep the robot's recent tries until PPO is ready to learn from them.

	A rollout is like a notebook of attempts: what the robot saw, what it did,
	what reward it got, and what the critic thought would happen. This buffer
	stores that notebook using ordinary Python lists, so it needs no ML package.
	"""

	def __init__(self) -> None:
		self._observations: list[list[float]] = []
		self._actions: list[list[float]] = []
		self._rewards: list[float] = []
		self._values: list[float] = []
		self._next_values: list[float] = []
		self._log_probs: list[float] = []
		self._terminated: list[bool] = []
		self._episode_ends: list[bool] = []

	def __len__(self) -> int:
		"""Return how many actions are currently stored."""
		return len(self._rewards)

	def add(
		self,
		observation: Sequence[float],
		action: Sequence[float],
		reward: float,
		value: float,
		next_value: float,
		log_prob: float,
		terminated: bool,
		episode_end: bool,
	) -> None:
		"""Save one robot action and what happened after it.

		``log_prob`` is how likely the old policy said this action was. PPO needs
		it later to compare the old policy with the updated policy.
		"""
		observation_values = [float(item) for item in observation]
		action_values = [float(item) for item in action]
		if not observation_values or not action_values:
			raise ValueError("Observations and actions must not be empty")
		if self._observations and len(observation_values) != len(self._observations[0]):
			raise ValueError("Every observation must have the same size")
		if self._actions and len(action_values) != len(self._actions[0]):
			raise ValueError("Every action must have the same size")
		if terminated and not episode_end:
			raise ValueError("A terminated task must also mark the episode as ended")

		self._observations.append(observation_values)
		self._actions.append(action_values)
		self._rewards.append(float(reward))
		self._values.append(float(value))
		self._next_values.append(float(next_value))
		self._log_probs.append(float(log_prob))
		self._terminated.append(bool(terminated))
		self._episode_ends.append(bool(episode_end))

	def make_batch(
		self,
		gamma: float = 0.99,
		gae_lambda: float = 0.95,
		normalize_advantages: bool = True,
	) -> PPOBatch:
		"""Prepare stored tries and calculate the targets PPO learns from."""
		if not self._rewards:
			raise ValueError("Cannot make a batch from an empty rollout")

		advantages, returns = compute_gae(
			self._rewards,
			self._values,
			self._next_values,
			self._terminated,
			self._episode_ends,
			gamma=gamma,
			gae_lambda=gae_lambda,
		)
		if normalize_advantages:
			average = sum(advantages) / len(advantages)
			spread = sqrt(
				sum((item - average) ** 2 for item in advantages) / len(advantages)
			)
			advantages = [(item - average) / (spread + 1e-8) for item in advantages]

		return PPOBatch(
			observations=list(self._observations),
			actions=list(self._actions),
			old_log_probs=list(self._log_probs),
			values=list(self._values),
			advantages=advantages,
			returns=returns,
		)

	def clear(self) -> None:
		"""Forget this rollout after PPO has finished learning from it."""
		self.__init__()


@dataclass(frozen=True)
class PPOLosses:
	"""Numbers PPO uses to judge an update; they do not update a network."""

	policy: float
	value: float
	entropy: float
	total: float
	approximate_kl: float
	clip_fraction: float


def calculate_ppo_losses(
	old_log_probs: Sequence[float],
	new_log_probs: Sequence[float],
	advantages: Sequence[float],
	values: Sequence[float],
	returns: Sequence[float],
	entropies: Sequence[float] | None = None,
	clip_ratio: float = 0.2,
	value_coefficient: float = 0.5,
	entropy_coefficient: float = 0.01,
) -> PPOLosses:
	"""Calculate PPO's clipped policy loss and critic loss for one mini-batch.

	The policy loss discourages the new policy from changing action
	probabilities too much. The value loss teaches the critic to better predict
	returns. Entropy rewards keeping some action variety while the robot learns.

	This function only calculates numbers. A neural-network library is still
	needed to calculate gradients and actually change the policy and critic.
	"""
	item_count = len(old_log_probs)
	input_lengths = (
		len(new_log_probs),
		len(advantages),
		len(values),
		len(returns),
	)
	if item_count == 0:
		raise ValueError("Cannot calculate PPO losses for an empty mini-batch")
	if any(length != item_count for length in input_lengths):
		raise ValueError("All PPO loss inputs must have the same length")
	if entropies is not None and len(entropies) != item_count:
		raise ValueError("Entropy values must match the mini-batch size")
	if not 0.0 < clip_ratio < 1.0:
		raise ValueError("clip_ratio must be between 0 and 1")
	if value_coefficient < 0.0 or entropy_coefficient < 0.0:
		raise ValueError("Loss coefficients must not be negative")

	policy_objective = 0.0
	approximate_kl = 0.0
	clipped_count = 0
	value_error = 0.0
	for old_log_prob, new_log_prob, advantage, value, target in zip(
		old_log_probs,
		new_log_probs,
		advantages,
		values,
		returns,
	):
		# A probability ratio near 1 means the policy barely changed this action.
		ratio = exp(new_log_prob - old_log_prob)
		clipped_ratio = min(max(ratio, 1.0 - clip_ratio), 1.0 + clip_ratio)
		policy_objective += min(ratio * advantage, clipped_ratio * advantage)
		approximate_kl += old_log_prob - new_log_prob
		clipped_count += int(abs(ratio - 1.0) > clip_ratio)
		value_error += (value - target) ** 2

	policy_loss = -policy_objective / item_count
	value_loss = 0.5 * value_error / item_count
	mean_entropy = 0.0 if entropies is None else sum(entropies) / item_count
	total_loss = (
		policy_loss
		+ value_coefficient * value_loss
		- entropy_coefficient * mean_entropy
	)
	return PPOLosses(
		policy=policy_loss,
		value=value_loss,
		entropy=mean_entropy,
		total=total_loss,
		approximate_kl=approximate_kl / item_count,
		clip_fraction=clipped_count / item_count,
	)
