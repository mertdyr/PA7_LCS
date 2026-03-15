#!/usr/bin/env python3

from is_lcs.Game import Game
from is_lcs.Agents import Opponent
from TicTacToe_Template import LCSAgent
from is_lcs.Renderer import RenderSimulation
import matplotlib.pyplot as plt
from is_lcs.Statistic import Statistic
import tqdm

from argparse import ArgumentParser

parser = ArgumentParser(description="Play TicTacToe with the LCS Agent against an AI-opponent")
parser.add_argument("-d", "--difficulty", type=int, choices=range(5), default=0,
                    help="Board start state more executed actions are easier")
parser.add_argument("-o", "--opponent", choices=["random", "better"], help="Which opponent should be played against")
parser.add_argument("-v", "--verbose", action="store_true", help="More output for debugging purposes")
parser.add_argument("-n", "--games", type=int, default=5, help="Number of games to play")
parser.add_argument("-s", "--seed", type=int, help="Random seed for deterministic results")

args = parser.parse_args()

agent = LCSAgent(seed=args.seed, debug=args.verbose)

stats = Statistic()


for i in tqdm.trange(args.games):
    seed = args.seed+i if args.seed is not None else None
    game = Game(Opponent(randomness=1), seed=seed, debug=args.verbose)
    history, result = game.run(agent)
    stats.add_result(result)
#    if i%100 == 0:
#        print(f"Games played {i}")
    if i == args.games-1:
        if args.verbose:
            print(history)
        viz = RenderSimulation(history)
        plt.show()
        print(agent)
print(stats)
stats.render()
