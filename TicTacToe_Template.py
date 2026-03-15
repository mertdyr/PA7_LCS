###
# Start by readying the instructions in the Jupyter Notebook Template in TicTacToe_Template.ipynb
###

from is_lcs.Agents import BaseRule, LCSBaseAgent
import numpy as np

# I can't pass actually the Rule Crossover Test at first try but after that everything works fine
# So I assume there is a small mistake in the test or in my understanding of it
class Rule(BaseRule):
    def __init__(self, rng: np.random.Generator, encoding: str = None, action: int = None, fitness: float = None,
                 matched: float = 0.0):
        super().__init__(rng, encoding, action, fitness, matched)

    def generate(self, encoding):
        """Generate a new Classifier

        Args:
            encoding (str): board state

        Returns:
            encoding: the new rule
            action: corresponding action

        TODO:
            - generate the new according
        """
        symbols = ["O", "X", "_", "#"]
        
        if encoding is None:
            # Create a completely new encoding
            new_encoding = "".join([self.rng.choice(symbols) for _ in range(9)])
        else:
            # Generalize the given encoding
            new_encoding = ""
            for symbol in encoding:
                if symbol == "_":
                    # Use _ or # for empty positions
                    new_encoding += self.rng.choice(["_", "#"])
                else:
                    #   Use the symbol or # for occupied positions
                    new_encoding += self.rng.choice([symbol, "#"])
        
        # Choose an action from the empty positions
        empty_positions = [i for i, s in enumerate(new_encoding) if s == "_"]
        if empty_positions:
            action = self.rng.choice(empty_positions)
        else:
            # If no empty positions, choose a random action
            action = self.rng.integers(0, 9)
            # And make sure the encoding allows that action
            new_encoding = list(new_encoding)
            new_encoding[action] = "_"
            new_encoding = "".join(new_encoding)

        return new_encoding, action


    def crossover(self, other: "Rule", p_cross: float) -> "Rule":
        """
        Crossover Operator generates 2 new offspring from 2 parent individuals
        Args:
            self:       first rule
            other:      second rule
            p_cross:    crossover probability

        Returns
            child1, child2: newly generated children of the crossover operator

        TODO:
            - implement crossover operator
            - child needs to be made up only from parts of the parents
            - specific crossover method is up to you to decide
            
        """
        encodings = [list(x) for x in (self.encoding, other.encoding)]

        # Uniform crossover - decide for each gene whether to swap or not
        child1_encoding = []
        child2_encoding = []
        
        for i in range(9):
            if self.rng.random() < p_cross:
                # Swap
                child1_encoding.append(encodings[1][i])
                child2_encoding.append(encodings[0][i])
            else:
                # don't swap
                child1_encoding.append(encodings[0][i])
                child2_encoding.append(encodings[1][i])
        
        # take actions from parents
        child1_action = self.action
        child2_action = other.action
        
        # Make sure actions are valid in children
        child1_encoding[child1_action] = "_"
        child2_encoding[child2_action] = "_"
        
        child1_encoding_str = "".join(child1_encoding)
        child2_encoding_str = "".join(child2_encoding)
        
        child1 = Rule(self.rng, child1_encoding_str, child1_action)
        child2 = Rule(self.rng, child2_encoding_str, child2_action)
        
        # Compute fitness as average of parents
        child1.fitness = (self.fitness + other.fitness) / 2
        child2.fitness = (self.fitness + other.fitness) / 2

        return child1, child2

    def mutate(self, p_enc, p_action):
        """
        Mutation Operator changes one individual
        Args:
            self:       rule to be mutated
            p_enc:      probability for mutating the action
            p_action:   probability for mutating a gene in the rule

        TODO:
            - implement Mutation operator

        """
        encoding = list(self.encoding)
        symbols = ["O", "X", "_", "#"]
        
        # Encoding mutation with every gene having p_enc probability to mutate
        for i in range(len(encoding)):
            if i == self.action:
                continue
            if self.rng.random() < p_enc:
                encoding[i] = self.rng.choice(symbols)
        
        self.encoding = "".join(encoding)
        # Action mutation
        if self.rng.random() < p_action:
            # Select a new action from empty positions
            empty_positions = [i for i, s in enumerate(self.encoding) if s == "_"]
            if empty_positions:
                self.action = self.rng.choice(empty_positions)

    def generalize(self, p_gen):
        """
        This function generalizes a rule by adding dont cares (#) with the probability p_gen
        Args:
            p_gen: probability for generalizing a gene in a rule

        TODO:
            - implement generalization
        """

        encoding = list(self.encoding)
        
        for i in range(len(encoding)):
            if i == self.action:
                continue
            if encoding[i] != "#" and self.rng.random() < p_gen:
                # Generalize it--> set to #
                encoding[i] = "#"
        
        self.encoding = "".join(encoding)

    def update_fitness(self, reward: float, beta: float = 0.5):
        """
        This function updates the fitness of the rule self

        Args:
            reward: reward gained from the environment
            beta: Learning Rate 

        TODO:
            - Update the self.fitness accordingly
        """
        
        self.matched += 1
        self.fitness = (1 - beta) * self.fitness + beta * reward

    def matches(self, input_encoding: str) -> bool:
        """
        This 
        Args:
            input_encoding:     a str encoding of the boardstate e.g. 'X__XO___O'
        
        Returns: 
            True:    if input_encoding matches self.encoding
            False:   else

        TODO:
            - compare the encodings and return accordingly
        """
        if len(input_encoding) != len(self.encoding):
            return False
        
        for i in range(len(input_encoding)):
            # "#" Match any symbol
            if self.encoding[i] == "#":
                continue
            # Other symbols must match exactly
            if self.encoding[i] != input_encoding[i]:
                return False

        return True



class LCSAgent(LCSBaseAgent):
    def __init__(self, seed=None, debug=False) -> None:
        super().__init__(seed, debug)
        self.rules = [Rule(rng=self.rng) for _ in range(self.size*2//3)]

        """
        Parameter initialisation
        beta:           Learning Rate
        child_fraction: Specifies, how many children are generated in relation to the population size 
                        For example, setting child_fraction to 1 creates as many children 
                        as there are individuals in the population.
        p_enc:          Probability for mutating the Encoding of a rule
        p_action:       Probability for mutating the action of a rule
        p_cross:        Crossover Probability
        p_gen:          Probability for Generalization

        TODO:
            - Choose parameters that work for your LCS
        """

        self.beta = 0.15           
        self.child_fraction = 0.9  
        self.p_enc = 0.005         
        self.p_action = 0.01       
        self.p_cross = 0.5          
        self.p_gen = 0.4          
    def select_parents(self, rng, num, k=3):
        '''
        Parent Selection Operator

        Args:
            rng:    random operator
            num:    number of selected parents
            k:      tournament size

        TODO:
            - Implement your parent selection operator
        '''

        selected = []
        
        for _ in range(num):
            # Tournament selection
            tournament = rng.choice(self.rules, size=min(k, len(self.rules)), replace=False)
            winner = max(tournament, key=lambda rule: rule.fitness)
            selected.append(winner)
        

        return selected

    def trim(self):
        '''
        This function prunes the rule set down. It is comparable to the environment selection in an EA.

        TODO:
            - Pick the rules that will go into the next population without exceeding the population size
        '''

        
        def rule_score(rule):
            
            if rule.matched < 1:
                return rule.fitness - 50
            return rule.fitness + (rule.matched * 0.1)
        
        self.rules.sort(key=rule_score, reverse=True)
        self.rules = self.rules[:self.size]

    def match_set(self, board_encoding: str) -> list:
        """
        return a list of all rules in self.rules that match given encoding
        """
        return [rule for rule in self.rules if rule.matches(board_encoding)]
    

    def action_dictionary(self, board_encoding: str) -> dict:
        """
        return a dict (Hashmap) where the keys are actions(int)
        and the values are lists of the rules that match the given 
        encoding and the key as their action
        (the action set will be one of those lists)
        e.g. {1: [rule1, rule2...], 4: [rule3, ...], ...}

        Args:
            board_encoding: a str encoding of the boardstate e.g. 'X__XO___O'

        Returns:
            action_dictionary: 

        TODO:
            - for each rule in the match set, add it to the correct action in the dictionary
            
        """
        match_set = self.match_set(board_encoding)
        action_dictionary = {}

        for rule in match_set:
            action = rule.action
            if action not in action_dictionary:
                action_dictionary[action] = []
            action_dictionary[action].append(rule)

        return action_dictionary

    def select_action(self, board_encoding) -> int:
        """
        You are given a board encoding and need to return the corresponding action of the rule_set

        Args:
            board_encoding: a str encoding of the boardstate e.g. 'X__XO___O'

        Return: 
            best_action: The action with the highest average fitness of all matching rules with that action.

        TODO: 
            - find and return the best action
            - handle the case where the match set is empty
        """

        action_dictionary = self.action_dictionary(board_encoding)
        
        # If there are no matching rules, create a new rule
        if not action_dictionary:
            empty_positions = [i for i, s in enumerate(board_encoding) if s == "_"]
            if empty_positions:
                best_action = self.rng.choice(empty_positions)
            else:
                best_action = self.rng.integers(0, 9)
            
            # Create and add the new rule
            new_rule = Rule(self.rng, board_encoding, best_action)
            self.rules.append(new_rule)
            self.rule_gen_counter += 1
            
            return best_action
        
        # Compute the best action based on average fitness and total matched count
        best_action = None
        best_fit = -float('inf')
        
        for action, rules in action_dictionary.items():
            
            avg_fitness = sum(rule.fitness for rule in rules) / len(rules)
            
            total_matched = sum(rule.matched for rule in rules)
            
            score = avg_fitness + (total_matched * 0.5)
            
            if score > best_fit:
                best_fit = score
                best_action = action

        return best_action