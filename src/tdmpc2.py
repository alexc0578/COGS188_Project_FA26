"""Train the project-specific single-task TD-MPC2 implementation.

See manipulation.agents for the latent model, losses, and MPC planner.
"""
from manipulation.agents import TDMPC2, WorldModel
from manipulation.train import main

if __name__ == '__main__':
    main('tdmpc2')
