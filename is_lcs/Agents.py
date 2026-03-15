from abc import ABC, abstractmethod
import numpy as np
from traceback import print_exc


class TicTacToeAgent(ABC):

    def __init__(self, debug=False):
        self.debug = debug
        self.memory = []

    def clear_memory(self):
        self.memory = []

    @abstractmethod
    def select_action(self, board_encoding):
        return

    def action(self, board_encoding):
        action = self.select_action(board_encoding)
        self.memory += [(board_encoding, action)]
        if self.debug:
            print(f"{self}: {board_encoding} -> {action}")
        return action

    def evaluation(self, reward):
        pass

    def __str__(self):
        return self.__class__.__name__

    def __repr__(self):
        return str(self)


class Opponent(TicTacToeAgent):
    def __init__(self, randomness: float = 0.5, seed=None, debug=False):
        super().__init__(debug=debug)
        self.rng = np.random.default_rng(seed=seed)
        self.randomness = randomness

    def select_action(self, board_encoding):

        priorities = [4, 0, 2, 6, 8, 1, 3, 5, 7]

        available_moves = self.get_available_moves(board_encoding)
        if len(available_moves) == 0:
            raise ValueError("Keine verfügbaren Züge!")

        if self.rng.random() < self.randomness:
            return self.rng.choice(available_moves)
        else:
            for move in priorities:
                if move in available_moves:
                    return move
            return available_moves[0]

    def get_available_moves(self, board_encoding):
        board = np.array(list(board_encoding))
        return np.where(np.array(board) == "_")[0]


class BaseRule:
    fitness: float = 0.0
    times_matched: int = 0
    encoding: str
    action: str

    def __init__(self, rng: np.random.Generator, encoding: str = None, action: int = None, fitness: float = 0.0,
                 matched: float = 0.0):
        self.rng = rng
        
        if encoding is not None:
            encoding = list(encoding)

        if encoding is None or action is None:
            encoding, action = self.generate(encoding)

        self.age = 0

        assert encoding is not None and action is not None
        self.encoding = "".join([str(x) for x in encoding])
        self.action = action
        self.fitness = 0 if fitness is None else fitness
        self.matched = 0

    @abstractmethod
    def generate(self, encoding):
        """Generate encoding when there is none

        Args:
            encoding: a string of a board state or None

        Returns:
            new_encoding: string of the new encoding
            action: the action
        """
        new_encoding = "#########"
        action = 0

        return new_encoding, action

    @abstractmethod
    def matches(self, input_encoding: str) -> bool:
        """checks wether an input matches the rule

        Args:
            input_encoding (str): a rule

        Returns:
            bool: Whether an input matches the rule
        """
        return False

    @abstractmethod
    def crossover(self, other: "BaseRule", p: float = 0.5) -> "BaseRule":
        """
        takes another Rule as input and
        returns a single child rule who's encoding is a crossover of self and other
        specific crossover method is up to you to decide,
        but the child needs to be made up only from parts of the parents
        meaning there should be no mutation included in this method
        """
        return self, other

    @abstractmethod
    def mutate(self, p_enc=1/8, p_action=1/16):
        pass

    @abstractmethod
    def generalize(self, p=2/8):
        pass

    @abstractmethod
    def update_fitness(self, reward: float, beta: float = 0.5):
        self.times_matched += 1
        pass

    def __repr__(self) -> str:
        # defines how Rule will be converted to str by print() etc.
        return f"{self.encoding} -> {self.action}: f: {self.fitness:.1f}, m: {self.matched:.1f}, a: {self.age}"

    def __eq__(self, other):
        return self.encoding == other.encoding and self.action == other.action

    def __lt__(self, other):
        if self.encoding < other.encoding:
            return True
        if self.encoding == other.encoding:
            return self.action < other.action


class LCSBaseAgent(TicTacToeAgent):
    def __init__(self, seed=None, debug=False):
        super().__init__(debug=debug)
        self.size = 1000
        self.rng = np.random.default_rng(seed)
        self.eval_counter = 0
        self.rule_gen_counter = 0

        self.evolution_period = 10
        self.p_enc = 0
        self.p_action = 0
        self.p_cross = 0

    @abstractmethod
    def select_parents(self, rng, num):
        return []

    @abstractmethod
    def trim(self):
        return self.rules[:self.size*2//3]

    @abstractmethod
    def match_set(self, board_encoding: str) -> list:
        """
        return a list of all rules in self.rules that match given encoding
        """
        return []

    @abstractmethod
    def action_dictionary(self, board_encoding: str) -> dict:
        """
        return a dict (Hashmap) where the keys are actions(int)
        and the values are lists of the rules that match the given encoding and the key as their action
        (the action set will be one of those lists)
        e.g. {1: [rule1, rule2...], 4: [rule3, ...], ...}
        """
        return {}

    @abstractmethod
    def select_action(self, board_encoding) -> int:
        """
        You are given a board encoding and need to return corresponding action of the rule_set
        """
        return self.rng.integers(0, 9)

    def evaluation(self, fitness):
        """
        endstate: -1 for loss, 0 for draw, 1 for win
        this method will be called after e =ach game to update the fitness values of rules
        """

        """If lose_invalid: punish the last executed rule only"""
        memory = self.memory
        if fitness == -150:
            memory = self.memory[-1:]

        for board, action in memory:
            if self.debug:
                print(f"{board} -> {action}")
            try:
                if action not in self.action_dictionary(board):
                    print(f"Action {action} not in Action Dictionary {self.action_dictionary(board)}. Evaluation not possible.")
                    continue
                rules = self.action_dictionary(board)[action]
                for rule in rules:
                    rule.update_fitness(fitness, self.beta)
                if fitness == -150:
                    print(self.memory[-1], rules)
            except KeyError:
                print("Action Dictionary: ", self.action_dictionary(board))
                print_exc()

        """Evolve after evolution_period games"""
        if self.eval_counter % self.evolution_period == self.evolution_period - 1:
            self.evolve()
        self.eval_counter = self.eval_counter + 1

    def evolve(self):
        self.trim()
        for rule in self.rules:
            rule.age += 1
        parents = self.select_parents(self.rng, int(min(self.size, len(self.rules))*self.child_fraction)//2*2)
        for parent1, parent2 in zip(parents[::2], parents[1::2]):
            child1, child2 = parent1.crossover(parent2, self.p_cross)
            child1.mutate(self.p_enc, self.p_action)
            child2.mutate(self.p_enc, self.p_action)
            self.rules.append(child1)
            self.rules.append(child2)
        self.trim()

    def __repr__(self):
        return str(self)

    def __str__(self):
        out = f"LCSAgent - Rules (Generated: {self.rule_gen_counter}):\n"
        for rule in reversed(sorted(self.rules, key=lambda x: x.matched*100+x.fitness)):
            out += f"\t{rule}\n"
        return out
