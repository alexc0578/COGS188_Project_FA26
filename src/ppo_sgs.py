"""PPO with success-guided sampling of shared demonstration start states."""
from manipulation.agents import Policy
from manipulation.env import BatchTask, StartSampler
from manipulation.train import gae, main

if __name__ == '__main__':
    main('ppo_sgs')
