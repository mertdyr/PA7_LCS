from .Game import Game
from .Statistic import Statistic
from .Agents import TicTacToeAgent, Opponent
import numpy as np
from abc import abstractmethod
from traceback import print_exc


class Test:
    def __init__(self, seed: int = None):
        self.seed = seed

    @abstractmethod
    def __call__(self) -> bool:
        pass


class RuleTest(Test):
    def __init__(self, Rule: type, n: int, seed: int = None):
        super().__init__(seed)
        self.Rule = Rule
        self.rng = np.random.default_rng(self.seed)
        self.n = n

    def __call__(self) -> bool:
        assert self.Rule is not None
        try:
            rules = [self.Rule(self.rng) for _ in range(self.n)]
        except Exception:
            print("Rule Generation failed with Exception!")
            print_exc()
            return False
        try:
            return self.run(rules)
        except Exception:
            print("Rule Test Execution failed:")
            print_exc()
            return False

    @abstractmethod
    def run(self) -> bool:
        return False

    @staticmethod
    def to_numpy(rules):
        symbol_matrix = np.array([list(x.encoding) for x in rules])
        action_vector = np.array([x.action for x in rules])
        return symbol_matrix, action_vector

    @staticmethod
    def compute_change_frequency(old, new):
        return [np.sum(old[i] != new[i])/np.prod(old[i].shape) for i in range(2)]


class RuleGenTest(RuleTest):
    def __init__(self, Rule: type, n: int, seed: int = None):
        super().__init__(Rule, n, seed)

    def run(self, rules) -> bool:
        actions = np.zeros(9)
        symbols = {"O": 0, "X": 0, "#": 0, "_": 0}
        for rule in rules:
            if rule.encoding[rule.action] != "_":
                print(f"Invalid rule generated: action {rule.action} is not free in encoding {rule.encoding}!")
                return False
            actions[rule.action] += 1
            for symbol in rule.encoding:
                symbols[symbol] += 1
        action_dist = actions/len(rules)
        if (np.abs(action_dist - 1/8) > 1/16).any():
            print(f"Actions inhomogeneusly distributed: {action_dist}")
            return False
        symbol_dist = np.array(list(symbols.values()))/(len(rules)*9)
        if (np.abs(symbol_dist - 1/4) > 1/8).any():
            print(f"Symbols inhomogeneusly distributed: {symbols.keys()} -> {symbol_dist}")
            return False
        print("Passed Rule generation tests!")
        return True


class RuleMutationTest(RuleTest):
    def __init__(self, Rule: type, n: int, seed: int = None):
        super().__init__(Rule, n, seed)

    def run(self, rules) -> bool:
        base_p_enc = 1/8
        base_p_action = 1/16
        for i in range(3):

            this_rules = rules[i::3]
            this_p_enc = base_p_enc * (i+1)
            this_p_action = base_p_action * (i+1)

            orig = self.to_numpy(this_rules)

            try:
                for rule in this_rules:
                    rule.mutate(this_p_enc, this_p_action)
            except Exception:
                print("Rule Generation failed with Exception!")
                print_exc()
                return False

            symbol_matrix, action_vector = self.to_numpy(this_rules)

            invalid_action = np.where(symbol_matrix[np.arange(len(this_rules)), list(action_vector)] != "_")[0]
            if len(invalid_action) > 0:
                print(f"Invalid rules after mutation: action is not guaranteed to be executable:\
                \n{list(np.array(this_rules)[invalid_action])}")
                return False

            p_enc, p_action = self.compute_change_frequency(orig, (symbol_matrix, action_vector))
            if abs(p_enc - this_p_enc) > 0.1:
                print(f"Encoding mutation probability is not correct: {p_enc:.3f} <-> {this_p_enc}")
                return False

            if abs(p_action - this_p_action) > 0.1:
                print(f"Action mutation probability is not correct: {p_action:.3f} <-> {this_p_action}")
                return False

        print("Passed Rule Mutation tests!")
        return True


class RuleCrossoverTest(RuleTest):
    def __init__(self, Rule: type, n: int, seed: int = None):
        super().__init__(Rule, n, seed)

    def run(self, rules) -> bool:
        rules = np.reshape(rules, (-1, 2))
        base_p = 0.25
        for i in range(3):
            this_rules = rules[i::3]
            this_p = base_p * (i + 1)

            orig = self.to_numpy(this_rules.flatten())

            try:
                for i, parents in enumerate(this_rules):
                    this_rules[i] = parents[0].crossover(parents[1], this_p)
            except Exception:
                print("Rule Generation failed with Exception!")
                print_exc()
                return False

            symbol_matrix, action_vector = self.to_numpy(this_rules.flatten())

            invalid_action = np.where(symbol_matrix[np.arange(len(symbol_matrix)), list(action_vector)] != "_")[0]
            if len(invalid_action) > 0:
                print(f"Invalid rules after crossover: action is not guaranteed to be executable:\
                \n{list(np.array(this_rules)[invalid_action//2, invalid_action%2])}")
                return False

            "Compensate for same symbols in parents"
            orig_symbols = np.array([[list(x.encoding) for x in rules[:, i]] for i in range(2)])
            p_diff = np.sum(orig_symbols[:, 0] != orig_symbols[:, 1]) / len(orig_symbols) / 9

            p_enc, p_action = self.compute_change_frequency(orig, (symbol_matrix, action_vector))

            if p_action != 0:
                print("Crossover incorrectly changed action!")
                return False

            if abs(p_enc - p_diff * this_p) > 0.1:
                print(f"Crossover probability is not correct: {p_enc:.3f} <-> {p_diff*this_p}")
                return False

        print("Passed Rule Crossover test!")
        return True


class RuleGeneralizationTest(RuleTest):
    def __init__(self, Rule: type, n: int, seed: int = None):
        super().__init__(Rule, n, seed)

    def run(self, rules) -> bool:
        base_p = 2/8

        for rule in rules:
            rule.encoding = rule.encoding.replace("#", "_")

        for i in range(3):
            this_rules = rules[i::3]
            this_p = base_p * (i + 1)

            orig = self.to_numpy(this_rules)

            try:
                for rule in this_rules:
                    rule.generalize(this_p)
            except Exception:
                print("Rule Generation failed with Exception!")
                print_exc()
                return False

            symbol_matrix, action_vector = self.to_numpy(this_rules)

            invalid_action = np.where(symbol_matrix[np.arange(len(symbol_matrix)), list(action_vector)] != "_")[0]
            if len(invalid_action) > 0:
                print(f"Invalid rules after generalization: action is not guaranteed to be executable:\
                \n{list(np.array(this_rules)[invalid_action])}")
                return False

            p_enc, p_action = self.compute_change_frequency(orig, (symbol_matrix, action_vector))

            if p_action != 0:
                print("Generalization incorrectly changed action!")
                return False

            if abs(p_enc - this_p) > 0.1:
                print(f"Generalization probability is not correct: {p_enc:.3f} <-> {this_p}")
                return False
        print("Passed Rule Generalization Test")
        return True


class AgentTest(Test):
    def __init__(self, Rule: type, Agent: type, seed: int = None, debug: bool = False):
        super().__init__(seed)
        self.Rule = Rule
        self.Agent = Agent
        self.rng = np.random.default_rng(self.seed)
        self.debug = debug

    @abstractmethod
    def run(self, agent, input) -> bool:
        pass

    def __call__(self) -> bool:
        assert self.Rule is not None
        assert self.Agent is not None

        try:
            rules = [
                self.Rule(self.rng, "_#XO_#XO_", 0,  50, 1),
                self.Rule(self.rng, "####_####", 0,  70, 1),
                self.Rule(self.rng, "#_XO#_XO#", 4,  10, 1),
                self.Rule(self.rng, "_________", 4, 100, 1),
                self.Rule(self.rng, "OX#_#OX#_", 8,   0, 1)
            ]
        except Exception:
            print("Rule Generation failed with Exception!")
            print_exc()
            return False

        try:
            agent = self.Agent(debug=self.debug)
            assert isinstance(agent, TicTacToeAgent)
            agent.rules = rules
        except Exception:
            print("Agent Generation failed with Exception!")
            print_exc()
            return False

        try:
            return self.run(agent, "__XO__XO_")
        except Exception:
            print("Agent Test Execution failed:")
            print_exc()
            return False


class AgentMatchSetTest(AgentTest):
    def __init__(self, Rule: type, Agent: type, seed: int = None, debug: bool = False):
        super().__init__(Rule, Agent, seed, debug)

    def run(self, agent, input) -> bool:
        match_set = agent.match_set(input)
        if agent.rules[0] in match_set and agent.rules[1] in match_set and agent.rules[2] in match_set:
            print("Passed Agent Match Set Test!")
            return True
        else:
            print(f"Match Set {match_set} on input {input} does not fit rules!\n {agent}")
            return False


class AgentActionDirTest(AgentTest):
    def __init__(self, Rule: type, Agent: type, seed: int = None, debug: bool = False):
        super().__init__(Rule, Agent, seed, debug)

    def run(self, agent, input) -> bool:
        action_dir = agent.action_dictionary(input)
        if 0 not in action_dir or 4 not in action_dir:
            print("Action Dictionary doesnt contain correct action.")
            return False
        if (action_dir[0] != agent.rules[0:2] or action_dir[0] != agent.rules[1:0:-1])\
           and action_dir[4] == agent.rules[2:3]:
            print("Passed Agent Action Directory Test!")
            return True
        else:
            print(f"Action Dictionary {action_dir} of input {input} does not fit rules!\n {agent}")

        return False


class AgentActionSelTest(AgentTest):
    def __init__(self, Rule: type, Agent: type, seed: int = None, debug: bool = False):
        super().__init__(Rule, Agent, seed, debug)

    def run(self, agent, input) -> bool:
        action = agent.select_action(input)
        if action == 0:
            print("Passed Agent Action Selection Test!")
            return True
        else:
            print(f"Action Selection {action} of input {input} does not fit rules!\n {agent}")

        return False


class AgentRewardTest(AgentTest):
    def __init__(self, Rule: type, Agent: type, seed: int = None, debug: bool = False):
        super().__init__(Rule, Agent, seed, debug)

    def run(self, agent, input) -> bool:
        agent.action(input)
        agent.beta = 0.5
        agent.evaluation(100)
        if agent.rules[0].fitness == 75 and agent.rules[1].fitness == 85:
            print("Passed Agent Action Reward Test!")
            return True
        else:
            print(f"Action fitness after reward of input {input} is not correct!\n {agent}")

        return False


class AgentTrimRuleSetTest(AgentTest):
    def __init__(self, Rule: type, Agent: type, seed: int = None, debug: bool = False):
        super().__init__(Rule, Agent, seed, debug)

    def run(self, agent, input) -> bool:
        # Giving the agent a rule set of 5 rules, then specify the max size of rule set to smaller than 5
        # Then we call trim and check if the trimmed rule set is smaller than the new max size

        agent.size = 3
        agent.trim()

        if len(agent.rules) > agent.size:
            print("Failed Agent Trim Rule Set Test")
            return False
        else: 
            print("Passed Agent Trim Rule Set Test!")

        return True


class FinalTest(Test):
    def __init__(self, Agent: type, difficulty: float, win_rate: float, training: int, eval: int,
                 seed: int = None, debug: bool = False):
        self.Agent = Agent
        self.difficulty = difficulty
        self.win_rate = win_rate
        self.training = training
        self.eval = eval
        self.seed = seed
        self.debug = debug

    def __call__(self) -> bool:
        seed = self.seed
        agent = self.Agent(debug=self.debug)

        stats = Statistic()

        for i in range(self.training + self.eval):
            seed = seed+1 if seed is not None else None
            game = Game(Opponent(self.difficulty, seed=seed), seed=seed, debug=self.debug)
            _, result = game.run(agent)
            if i >= self.training:
                stats.add_result(result)

        win_rate = stats.win_rate()
        if win_rate >= self.win_rate:
            print(f"Won {win_rate*100}% > {self.win_rate*100}% of games against "
                  f"an opponent of difficulty {self.difficulty}")
            return True
        else:
            print(f"Failed to win more then {self.win_rate*100}% of games ({win_rate*100}) "
                  f"against an opponent of difficulty {self.difficulty}")

        return False


def run_tests(tests: list) -> bool:
    result = True
    for test in tests:
        result = result & test()
    return result
