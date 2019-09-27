This page currently contains likely disorganized notes on my thoughts.  If I can keep this project moving forward, I'll tidy it up into something more useful.

My view of the world of board game AI is unfortunately limited.  I have read some, but have not worked enough projects to make things click together.  Most of my formal ideas and exposure to prior research are drawn from DeepMind's AlphaGo project (most specifically their [AlphaGo Zero paper](https://www.nature.com/articles/nature24270.epdf?author_access_token=VJXbVjaSHxFoctQQ4p2k4tRgN0jAjWel9jnR3ZoTv0PVW4gB86EEpGqTRDtpIz-2rmo8-KG06gqVobU5NSCFeHILHcVFUeMsbvwS-lxjqQGg98faovwjxeTUgZAUMnRQ) and to a lesser extent their [AlphaZero paper](https://science.sciencemag.org/content/362/6419/1140/tab-pdf), though I will pettily insist that I had planned a purely reinforcement-learning-trained AI back in 2015 after AlphaGo Lee's success).  As such, my notes here read as a contrast to their approach.

### Motivations for my different training approach
I am suspicious that the value + policy heads evaluation approach that DeepMind and others use.  It seems strange that superhuman AIs that use DRL have all converged on starting with all the hoshi, immediately invade the san-sans, then spend the rest of the game preventing the original hoshi moves from being very useful.  If invading the san-san truly invalidates the original hoshi move, why open with the hoshi?  If territory is truly superior to influence, why do they all open with influence-oriented moves that surrender territory to the inevitable san-san invasions?  I am only a three kyu (four ranks shy of shodan / one dan, which some people consider to be the start of the master level), so it is likely I am missing something.  However, I believe that the encouragement to play to maximize percentage of winning derails these AIs from playing cohesively.  If playing on the hoshi leads to a wash in terms of the win/loss ratio, then those moves are "safer" than other opening moves that might be used more consistently with their intended approaches.

Furthermore, I believe that the MCTS search technique is fundamentally flawed.  I believe it has been proven the minimax and its variants are guaranteed to lead to optimal play given either infinite search time or perfect heuristics (I can look for a source later).  Minimax will reject any lines of play that do not lead to the best possible outcome from a given position, so the evaluation of the position at the root of the search tree should be identical to the evaluation of the deepest, best possible leaf nodes.  MCTS instead averages all the outcomes that are searched on the assumption that the mean is probably correct.  However, this means that lines of play that the search tree rejected still directly affect the evaluation of the position overall.  Hypothetically, if a move leads to a line of play where there is only one correct variation that leads to the optimal outcome along with many other variations that lead to disaster, MCTS will rate that move poorly.  Minimax would instead conclude that that move was the best and disregard the other variations.

Thus, my idea is to try to train consistent deep networks that will generate the same score from the current position as it will several nodes deeper in the tree.  My hypothesis is that training the network in this way will lead to an agent that tries to walk the line between overplay and slack play.  I believe it will learn by primarily exploring what it thinks is the best moves and accumulating the knowledge of the variations' support and refutations.

### Intended network output
The AlphaGo agents and the other AIs they have inspired separate the idea of the value of a position and the policy for guiding the search.  Since I am training toward a minimax perspective, I see the two as the same thing: the value of a position is the best possible outcome the agent can achieve from that position.  No move that leads to an inferior outcome affects a position's value.

Thus, my intent is to train a network with just a policy head.  This policy head will be a tensor that has one vector of outputs for each possible move in the game.  This vector should represent the value for playing that move.  Determining the value of a position will just be the maximum move value (which can be negated as it is propagated up a negamax search tree).  Picking the move to play could be as simple as picking the move with the best value, or it could be made more interesting by adding random chance or other out-of-network logic.

My current plan for my Onitama AI is to have a five-element vector for each move.  The first five values will be softmax-generated values to show the odds of what the game's end result will be:

1. Probability that I will win by Way of the Stone (capturing my opponent's Master)
2. Probability that I will win by Way of the River (capturing my opponent's Dojo with my Master)
3. Probability that we will draw (not a valid result in the official Onitama rules, but a possibility the network needs to be prepared to handle to prevent infinitely long games)
4. Probability that opponent will win by Way of the Stone
5. Probability that opponent will win by Way of the River
6. Normalized best number of moves before game ends (zero means the game is already over, 1 is some yet undetermined number of moves)

Why am I training it to seek to predict odds of winning when I am so opposed to that concept above?  Onitama is not a game with points; it has a discrete outcome that can be represented via one-hot encoding.  As the network better learns the game, it should approach (though never reach) generating the one-hot encoding of the best possible outcome for each move.  These predictions just happen to be the probability of the move leading to the outcome according to the agent's understanding.  Both strongly predicting the wrong outcome and not being able to predict any outcome strongly indicate that the network has something to learn from the variations following that move.

### How to search the tree
One of the interesting ideas used by both AlphaGo Zero and Alpha Zero was to only search a limited number of nodes ahead, trying to strike a balance between deeply exploring the best candidate moves and exploring moves to find innovations the heuristic might currently miss.  They did this using a variant of the PUCT algorithm, using the following formula:
```
a_t = argmax_a(Q(s, a) + c_puct * P(s, a) * sqrt(sum_b(N(s, b))) / (1 + N(s, a))
    where a_t is the next action to search,
    s is the current game state,
    a is a legal action,
    Q(s, a) is the expected value of an action a given state s as far as current searching has determined,
    c_puct is "a constant determining the level of exploration",
    P(s, a) is the prior probability of selecting action a given state s, and
    N(s, a) is the number of times action a has been explored for state s
```
This formula will not work for my training approach.  Unless `c_puct` is set very low, this algorithm will tend to select moves that it was already likely to select.  The minimax approach means that a promising variation with a newly discovered catastrophic refutation is no longer a promising variation.  It is better to search the next most promising variation or a less explored variation than to spend more time on the current one.

I currently plan to use something like the following equation:
```
a_t = argmax_a(Q(s, a) / (1 + N(s, a))
    where everything is the same as above, except
    Q(s, a) is the minimax outcome determined by the search thus far
```
*TODO: Figure out how to use the length of the game inside `Q(s, a)`*