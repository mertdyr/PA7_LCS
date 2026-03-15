from TicTacToe_Template import *
from is_lcs.Tests import *

lcsAgent = LCSAgent()

tests = [
    RuleGenTest(Rule, 1000),
    RuleMutationTest(Rule, 1000),
    RuleCrossoverTest(Rule, 1000),
    RuleGeneralizationTest(Rule, 1000),
    AgentMatchSetTest(Rule, LCSAgent),
    AgentActionDirTest(Rule, LCSAgent),
    AgentActionSelTest(Rule, LCSAgent),
    AgentRewardTest(Rule, LCSAgent, debug = True),
    AgentTrimRuleSetTest(Rule, LCSAgent),
    FinalTest(LCSAgent, 0.1, 0.85 ,  250, 100),
    FinalTest(LCSAgent, 0.3, 0.8,  500, 100),
    FinalTest(LCSAgent, 0.5, 0.75 , 1000, 100), 
]

run_tests(tests)
