"""PPO baseline using the shared manipulation environment and training pipeline."""
from manipulation.agents import Policy
from manipulation.env import BatchTask
from manipulation.train import gae, main

if __name__ == '__main__':
    main('ppo')
