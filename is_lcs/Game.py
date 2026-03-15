from .GameState import GameState, EndState
from .Agents import TicTacToeAgent

import numpy as np
from copy import deepcopy
from traceback import print_exc


class Game:
    def __init__(self, opponent: TicTacToeAgent, moves_left: int = 4, seed: int = None, debug: bool = False):
        self.opponent = opponent
        self.moves_left = moves_left
        self.rng = np.random.default_rng(seed)
        self.debug = debug

    def random_board(self) -> np.ndarray:
        if self.moves_left == 4:
            return np.zeros((3, 3))
        indices = np.arange(9)
        self.rng.shuffle(indices)
        board = np.zeros(9)
        player_indices = indices[-(4-self.moves_left):]
        opponent_indices = indices[-(4-self.moves_left)*2:-(4-self.moves_left)]
        board[player_indices] = 1
        board[opponent_indices] = -1
        return np.reshape(board, (3, 3))

    def run(self, agent: TicTacToeAgent) -> (list, EndState):
        "Initialize gamestate"
        self.opponent.clear_memory()
        agent.clear_memory()
        states = [GameState(self.random_board())]
        while states[-1].check_for_end() != EndState.ONGOING:
            states = [GameState(self.random_board())]

        result = EndState.ONGOING

        while result == EndState.ONGOING:
            "Execute Agent"
            try:
                action = agent.action(states[-1].boardstate_to_encoding())
            except Exception:
                if self.debug:
                    print_exc()
                result = EndState.LOSE_INVALID
                break
            try:
                states.append(deepcopy(states[-1]))
                states[-1].change_board((action), 1)
            except ValueError:
                if self.debug:
                    print_exc()
                "Punish agent for invalid move"
                result = EndState.LOSE_INVALID
                break

            result = states[-1].check_for_end()

            if result != EndState.ONGOING:
                break

            "Execute Opponent"
            try:
                action = self.opponent.action(states[-1].boardstate_to_encoding())
            except Exception:
                if self.debug:
                    print_exc()
                result = EndState.WIN_INVALID
                break
            try:
                states.append(deepcopy(states[-1]))
                states[-1].change_board((action), -1)
            except ValueError:
                "Opponent did a mistake"
                if self.debug:
                    print(f"{self.opponent} did an invalid move {action}")
                    print_exc()
                result = EndState.WIN_INVALID
                break

            result = states[-1].check_for_end()

        assert result != EndState.ONGOING

        agent.evaluation(result.value * 100)

        return states, result
