# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action)
        newPos = successorGameState.getPacmanPosition()
        newFood = successorGameState.getFood()
        newGhostStates = successorGameState.getGhostStates()
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates]

        "*** YOUR CODE HERE ***"
        # Calculate distance to the nearest food pellet
        foodList = newFood.asList()
        minFoodDist = float("inf")
        for food in foodList:
            minFoodDist = min(minFoodDist, manhattanDistance(newPos, food))
        
        # Avoid active ghosts; if a ghost is 1 step away, the move is dangerous 
        for ghost in newGhostStates:
            dist = manhattanDistance(newPos, ghost.getPosition())
            if ghost.scaredTimer == 0 and dist < 2:
                return -float("inf")

        # Combine the game score with the food proximity feature 
        # We use 1/dist so that smaller distances result in higher evaluation scores
        foodScore = 1.0 / minFoodDist if foodList else 0
        return successorGameState.getScore() + foodScore
        return successorGameState.getScore()

def scoreEvaluationFunction(currentGameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """
        "*** YOUR CODE HERE ***"
        def value(state, depth, agentIndex):
            # Terminal state check: Win, Loss, or reached max depth 
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)
            
            # Agent 0 is always Pacman (Max player) 
            if agentIndex == 0:
                return maxValue(state, depth)
            else:
                return minValue(state, depth, agentIndex)

        def maxValue(state, depth):
            v = -float("inf")
            # Pacman explores all legal actions to find the maximum value 
            for action in state.getLegalActions(0):
                v = max(v, value(state.generateSuccessor(0, action), depth, 1))
            return v

        def minValue(state, depth, agentIndex):
            v = float("inf")
            # Move to next ghost or back to Pacman at the next depth level
            nextAgent = agentIndex + 1
            currentDepth = depth
            if nextAgent == state.getNumAgents():
                nextAgent = 0
                currentDepth += 1
            
            # Minimizing ghosts assume optimal adversarial play 
            for action in state.getLegalActions(agentIndex):
                v = min(v, value(state.generateSuccessor(agentIndex, action), currentDepth, nextAgent))
            return v

        # Root call: Returns the action that leads to the highest minimax value 
        return max(gameState.getLegalActions(0), key=lambda x: value(gameState.generateSuccessor(0, x), 0, 1))
        util.raiseNotDefined()

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        "*** YOUR CODE HERE ***"
        def alphaBeta(state, depth, agentIndex, alpha, beta):
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)
            
            if agentIndex == 0: # Pacman's Turn (Maximize)
                v = -float("inf")
                for action in state.getLegalActions(0):
                    v = max(v, alphaBeta(state.generateSuccessor(0, action), depth, 1, alpha, beta))
                    if v > beta: return v # Prune: found a value better than what Min will allow
                    alpha = max(alpha, v)
                return v
            else: # Ghosts' Turn (Minimize) 
                v = float("inf")
                nextAgent = agentIndex + 1
                nextDepth = depth
                if nextAgent == state.getNumAgents():
                    nextAgent = 0
                    nextDepth += 1
                for action in state.getLegalActions(agentIndex):
                    v = min(v, alphaBeta(state.generateSuccessor(agentIndex, action), nextDepth, nextAgent, alpha, beta))
                    if v < alpha: return v # Prune: found a value worse than what Max will allow
                    beta = min(beta, v)
                return v

        # Initialize alpha and beta at the root 
        alpha, beta, bestAction = -float("inf"), float("inf"), None
        score = -float("inf")
        for action in gameState.getLegalActions(0):
            v = alphaBeta(gameState.generateSuccessor(0, action), 0, 1, alpha, beta)
            if v > score:
                score, bestAction = v, action
            alpha = max(alpha, score)
        return bestAction
        util.raiseNotDefined()

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        "*** YOUR CODE HERE ***"
        def expectimax(state, depth, agentIndex):
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)
            
            actions = state.getLegalActions(agentIndex)
            if agentIndex == 0: # Maximize for Pacman
                return max(expectimax(state.generateSuccessor(0, a), depth, 1) for a in actions)
            else: # Average/Expectation for random ghosts 
                nextAgent = agentIndex + 1
                nextDepth = depth
                if nextAgent == state.getNumAgents():
                    nextAgent = 0
                    nextDepth += 1
                
                # Calculate the average score across all legal ghost moves 
                successors = [expectimax(state.generateSuccessor(agentIndex, a), nextDepth, nextAgent) for a in actions]
                return sum(successors) / float(len(successors))

        return max(gameState.getLegalActions(0), key=lambda x: expectimax(gameState.generateSuccessor(0, x), 0, 1))
        util.raiseNotDefined()

def betterEvaluationFunction(currentGameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: 
    State evaluation:   We weight the current score highly, then add bonuses 
                        for food proximity and being near 'scared' ghosts, while heavily 
                        penalizing being near active ghosts
    """
    "*** YOUR CODE HERE ***"
    pos = currentGameState.getPacmanPosition()
    food = currentGameState.getFood().asList()
    ghostStates = currentGameState.getGhostStates()
    
    # Start with the actual game score as the baseline [cite: 108]
    score = currentGameState.getScore()
    
    # Feature 1: Proximity to the closest food [cite: 219]
    foodDistances = [manhattanDistance(pos, f) for f in food]
    if foodDistances:
        score += 10.0 / min(foodDistances)
    
    # Feature 2: Proximity to ghosts [cite: 77]
    for ghost in ghostStates:
        dist = manhattanDistance(pos, ghost.getPosition())
        if ghost.scaredTimer > 0:
            # High bonus for hunting scared ghosts [cite: 16]
            score += max(10 - dist, 0) ** 2
        else:
            # Heavy penalty if an active ghost is adjacent
            if dist < 2:
                score -= 1000
                
    return score
    util.raiseNotDefined()

# Abbreviation
better = betterEvaluationFunction
