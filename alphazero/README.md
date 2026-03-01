# AlphaZero from Scratch — Tic-Tac-Toe + PyTorch

A complete, educational implementation of DeepMind's AlphaZero algorithm applied to Tic-Tac-Toe. Every component — neural network, Monte Carlo Tree Search, self-play, and training — is built from scratch with detailed comments explaining *why*, not just *how*.

---

## Table of Contents

1. [What is AlphaZero?](#what-is-alphazero)
2. [High-Level Flow](#high-level-flow)
3. [Component Deep Dive](#component-deep-dive)
   - [Game Engine (`game.py`)](#game-engine)
   - [Neural Network (`model.py`)](#neural-network)
   - [Monte Carlo Tree Search (`mcts.py`)](#monte-carlo-tree-search)
   - [Self-Play (`self_play.py`)](#self-play)
   - [Training (`train.py`)](#training)
   - [Evaluation (`evaluate.py`)](#evaluation)
4. [Key Design Decisions](#key-design-decisions)
5. [The Value Perspective Problem](#the-value-perspective-problem)
6. [Hyperparameters Explained](#hyperparameters-explained)
7. [How to Run](#how-to-run)
8. [What to Expect During Training](#what-to-expect-during-training)
9. [Further Reading](#further-reading)

---

## What is AlphaZero?

AlphaZero (Silver et al., 2017) is a reinforcement learning algorithm that learns to play board games at superhuman level with **zero human knowledge** — no opening books, no endgame tables, no hand-crafted heuristics. It learns entirely from self-play.

The core insight is beautifully simple:

> **A neural network learns to evaluate board positions and suggest moves.
> Tree search uses that network to look ahead and play better than the network alone.
> Then the network trains on the improved tree search results.
> Repeat.**

This creates a virtuous cycle: better network → better search → better training data → better network.

### Why Tic-Tac-Toe?

Tic-Tac-Toe is the simplest possible testing ground. It has only 5,478 reachable board states (compared to ~10^170 for Go), so the algorithm converges fast — typically under 25 iterations on a laptop. This lets you experiment, debug, and build intuition before scaling to harder games.

---

## High-Level Flow

```
┌─────────────────────────────────────────────────────┐
│                  AlphaZero Main Loop                 │
│                                                     │
│   for each iteration (1..25):                       │
│                                                     │
│     ┌──────────────┐                                │
│     │  1. Self-Play │  Current model plays itself    │
│     │    (100 games)│  using MCTS to generate        │
│     │              │  training positions              │
│     └──────┬───────┘                                │
│            │ (state, MCTS_policy, outcome) tuples    │
│            ▼                                        │
│     ┌──────────────┐                                │
│     │  2. Train     │  Update neural network on      │
│     │   (10 epochs) │  accumulated self-play data    │
│     └──────┬───────┘                                │
│            │ new model weights                       │
│            ▼                                        │
│     ┌──────────────┐                                │
│     │  3. Evaluate  │  New model vs old model        │
│     │  (40 games)   │  Accept only if win rate > 55% │
│     └──────┬───────┘                                │
│            │                                        │
│            ▼                                        │
│     ┌──────────────┐                                │
│     │  4. Checkpoint│  Save model + sanity check     │
│     │              │  vs random baseline              │
│     └──────────────┘                                │
└─────────────────────────────────────────────────────┘
```

---

## Component Deep Dive

### Game Engine

**File:** `game.py`

The game engine is **completely stateless** — every method takes the board as input and returns a new board or derived information. No mutable game state is stored anywhere.

```
Board: 3×3 numpy array
  Player 1 = +1
  Player -1 = -1
  Empty = 0
```

**Why stateless?** MCTS needs to simulate thousands of hypothetical game continuations from a single position. With a stateful engine, you'd need to carefully copy/undo game state. With a stateless engine, each MCTS node just holds a numpy array — simple, correct, and impossible to corrupt.

**Canonical board** — The network always sees the board from "my" perspective. Instead of training the network to understand both "I'm X" and "I'm O", we flip the board: `canonical = state × player`. This way, the current player's pieces are always +1 and the opponent's are always -1. This halves the effective state space the network must learn.

**3-channel encoding** — The canonical board is encoded into a `(3, 3, 3)` tensor:

| Channel | Meaning | Example |
|---------|---------|---------|
| 0 | My pieces | `state == +1` |
| 1 | Opponent pieces | `state == -1` |
| 2 | Empty squares | `state == 0` |

This binary encoding is more informative for convolutional networks than raw -1/0/+1 values, because each channel captures a distinct spatial pattern.

**Symmetry augmentation** — Tic-Tac-Toe's board has 8 symmetries (the dihedral group D₄): 4 rotations × 2 reflections. Every training example is expanded 8× by applying all symmetries to both the board encoding and the policy vector. This gives 8× more training data for free and helps the network generalise across equivalent positions.

---

### Neural Network

**File:** `model.py`

The network takes an encoded board and outputs two things simultaneously:
- **Policy** (π): a probability distribution over all 9 moves — "where should I play?"
- **Value** (v): a single number in [-1, +1] — "who's winning from here?"

```
Input: (batch, 3, 3, 3)
         │
    Conv2d(3→64, 3×3) + BatchNorm + ReLU
         │
    ┌────┴────┐
    │ ResBlock │ ×4  (64→64 channels, skip connections)
    └────┬────┘
         │
    ┌────┴────────────────┐
    │                     │
Policy Head           Value Head
Conv2d(64→32, 1×1)   Conv2d(64→3, 1×1)
BN + ReLU             BN + ReLU
Flatten (288)         Flatten (27)
Linear(288→9)        Linear(27→64) + ReLU
    │                 Linear(64→1) + Tanh
    │                     │
 logits (9)          value [-1,+1]
```

**Why ResNet?** Residual connections solve the vanishing gradient problem in deeper networks. Each ResBlock computes `output = ReLU(x + F(x))`, so gradients can flow directly through the skip connection. The original AlphaZero paper used 20–40 ResBlocks for Go; we use 4 since Tic-Tac-Toe is much simpler.

**Why dual heads?** Sharing a trunk between policy and value creates a powerful inductive bias: understanding *who is winning* (value) and *what to do about it* (policy) require similar board understanding. The shared features in the trunk capture this common knowledge, while the heads specialise.

**Why raw logits?** The policy head outputs raw logits, not softmax probabilities. This is intentional — MCTS needs to mask illegal moves *before* applying softmax. If we softmaxed inside the network, illegal moves would get small-but-nonzero probabilities.

**Why Tanh for value?** The game outcome is in {-1, 0, +1} (loss, draw, win). Tanh naturally maps to [-1, +1], matching this range. Sigmoid would map to [0, 1], requiring rescaling.

---

### Monte Carlo Tree Search

**File:** `mcts.py`

MCTS is the planning component — it uses the neural network to "think ahead" and produce better move probabilities than the raw network output.

#### The Search Loop (repeated `num_simulations` times)

```
1. SELECT    Walk down the tree, picking the most promising child
             at each level using the PUCT formula, until reaching
             an unexpanded leaf node.

2. EXPAND    Run the neural network on the leaf position to get
             (policy, value). Create child nodes for each legal move,
             using the policy as their prior probabilities.

3. BACKPROP  Send the value estimate back up the tree to the root,
             negating at each level (because parent and child are
             opponents — my gain is your loss).
```

#### PUCT Selection Formula

```
UCB(child) = -Q(child) + c_puct × P(child) × √N(parent) / (1 + N(child))
```

| Term | Meaning |
|------|---------|
| `-Q(child)` | Exploitation: prefer children where the *parent* does well (negate because child's Q is from child's perspective) |
| `P(child)` | Prior: neural network's initial guess at move quality |
| `√N(parent) / (1 + N(child))` | Exploration: bonus for rarely-visited children, decaying as they get more visits |
| `c_puct` | Controls exploration vs exploitation trade-off (we use 1.41 ≈ √2) |

**Why negate Q?** This is the #1 source of bugs in AlphaZero implementations. A child node stores its value from *its own perspective* (the opponent). If the opponent is doing well (high child Q), that's *bad* for the parent. So the parent wants to *minimise* child Q, which we implement by negating it in the UCB formula.

#### Dirichlet Noise

During self-play (training), we add Dirichlet noise to the root node's priors:

```
noisy_prior = (1 - ε) × network_prior + ε × Dir(α)
```

With `ε = 0.25` and `α = 0.3`. This ensures the agent doesn't always play the same moves, enabling it to explore the game tree and discover new strategies. During evaluation and actual play, noise is disabled.

#### Terminal Node Handling

When MCTS reaches a game-over position during selection, the value comes from the game rules (win/loss/draw), not the neural network. The value from `get_value_and_terminated` is from the *last mover's* perspective, but the terminal node belongs to the *next player*. So we negate it before backpropagation.

---

### Self-Play

**File:** `self_play.py`

Self-play generates training data by having the current model play against itself. Each game produces training examples of the form:

```
(encoded_board_state, MCTS_policy_distribution, game_outcome)
```

#### Temperature Schedule

| Moves 1–4 | Moves 5+ |
|-----------|----------|
| **Temperature = 1**: Sample action proportionally to MCTS visit counts. This maintains diversity in openings. | **Temperature → 0**: Always pick the most-visited action (greedy). This ensures strong play in the critical mid/end-game. |

**Why?** Without temperature, the model would play the same opening every game and never discover alternative strategies. But in later positions where the game is mostly decided, we want the strongest possible play to generate high-quality training signals.

#### Data Augmentation Pipeline

```
1 game ≈ 5-9 positions
  × 8 symmetries each
  = 40-72 training examples per game
  × 100 games per iteration
  = 4,000-7,200 new examples per iteration
```

This is critical for a small game like Tic-Tac-Toe where unique positions are limited.

---

### Training

**File:** `train.py`

#### Loss Function

The network is trained to match MCTS's outputs with a combined loss:

```
L = L_value + L_policy + L_regularisation
```

**Value loss** — Mean Squared Error:
```
L_value = MSE(v_predicted, z_actual)
```
Where `z ∈ {-1, 0, +1}` is the actual game outcome from that position's player's perspective.

**Policy loss** — Soft Cross-Entropy:
```
L_policy = -Σ (π_MCTS × log(softmax(logits)))
```

**Why soft cross-entropy instead of standard cross-entropy?** Standard `F.cross_entropy` expects integer class labels (hard targets). But MCTS produces a *distribution* over moves — e.g., `[0.7, 0.2, 0.1, 0, ...]`. The network should learn to match this full distribution, not just the argmax. So we manually compute `-(targets × log_softmax(logits)).sum()`.

**Regularisation** — L2 weight decay is applied via Adam's `weight_decay` parameter (`1e-4`). This prevents overfitting to the small replay buffer.

#### Replay Buffer

A circular `deque(maxlen=10000)` stores the most recent training examples. Old stale data from early iterations (when the model was weak) is automatically discarded as new, higher-quality data arrives.

---

### Evaluation

**File:** `evaluate.py`

Two types of evaluation happen each iteration:

1. **New vs Old model** — The updated model plays 40 games against the previous best model. It must achieve a >55% win rate (counting draws as half-wins) to be accepted. This prevents catastrophic forgetting — if a training step accidentally makes the model worse, we revert.

2. **Model vs Random** — A sanity check measuring how the model performs against a uniform-random baseline. This should climb steadily from ~50% (untrained) to >95% (well-trained).

Players alternate who goes first across games to eliminate first-mover advantage bias.

---

## Key Design Decisions

### 1. Stateless Game Engine
Every method takes state as input, returns new state. MCTS nodes hold plain numpy arrays. No copy/undo machinery, no aliasing bugs, no accidental state mutation.

### 2. Canonical Board (`state × player`)
The network always evaluates from "my" perspective. This means we only need to learn one set of patterns ("how to win when my pieces are +1") instead of two. For Tic-Tac-Toe this halves the state space; for more complex games, the reduction is even more significant.

### 3. Explicit Value Perspective Tracking
Every value in the codebase has a comment explaining whose perspective it represents. This is because perspective confusion is the single most common and hardest-to-debug error in AlphaZero implementations. A value might be correct but from the wrong player's viewpoint, causing the agent to *actively help* the opponent.

### 4. Soft Cross-Entropy Loss
MCTS produces distributions, not hard labels. Using `F.cross_entropy` (which expects hard integer targets) would throw away information. Soft cross-entropy preserves the full distribution and gives smoother gradients.

### 5. Board Symmetry Augmentation
Tic-Tac-Toe has 8 symmetries. Exploiting them gives 8× more training data and teaches the network that rotated/reflected positions are equivalent — without it, the network would have to independently learn that "X in the top-left corner" and "X in the top-right corner" (after rotation) are strategically similar.

---

## The Value Perspective Problem

This deserves its own section because it's the most subtle and error-prone part of any AlphaZero implementation.

There are **three different value perspectives** in the code:

| Location | Value represents | Perspective of |
|----------|------------------|----------------|
| `get_value_and_terminated` | +1 if last mover won | **Last mover** (whoever just placed a piece) |
| Neural network output | How good is this position | **Current player** (canonical board makes them +1) |
| `MCTSNode.value_sum` | Accumulated value | **Node's player** (whose turn it is at this node) |

During **backpropagation**, we negate the value at every level because parent and child are opponents. During **terminal handling**, we negate the game-rule value because it's from the last mover's perspective but the terminal node belongs to the next mover.

Getting any of these wrong produces an agent that plays *against itself* — actively choosing losing moves because it thinks they're winning from its perspective.

---

## Hyperparameters Explained

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `num_res_blocks` | 4 | Enough capacity for Tic-Tac-Toe without excessive computation |
| `num_hidden` | 64 | Channel count in conv layers; 64 is standard for small games |
| `lr` | 0.001 | Default Adam learning rate; works well empirically |
| `weight_decay` | 1e-4 | Mild L2 regularisation to prevent overfitting on small buffer |
| `num_simulations` | 100 | MCTS rollouts per move; more = stronger but slower |
| `c_puct` | 1.41 | ≈ √2, balancing exploration and exploitation in PUCT |
| `dirichlet_alpha` | 0.3 | Controls noise shape; lower = more peaked = less noise per action |
| `dirichlet_epsilon` | 0.25 | 25% noise / 75% network prior at root |
| `num_self_play_games` | 100 | Games per iteration; more = better data but slower |
| `temp_threshold` | 4 | Use random sampling for first 4 moves, then greedy |
| `num_iterations` | 25 | Outer training loops; Tic-Tac-Toe converges by ~20 |
| `batch_size` | 64 | Mini-batch size for SGD |
| `num_epochs` | 10 | Passes over replay buffer per iteration |
| `replay_buffer_size` | 10000 | Max stored examples; old data auto-discarded |
| `num_eval_games` | 40 | Games for model comparison; enough for statistical signal |
| `eval_win_threshold` | 0.55 | New model must beat old by >55% to be accepted |

---

## How to Run

### Install dependencies
```bash
pip install -r alphazero/requirements.txt
```

### Run all tests
```bash
python -m pytest alphazero/tests/ -v
```

### Train the agent
```bash
python -m alphazero
```
This runs the full 25-iteration training loop. On a laptop CPU, expect ~30-60 minutes depending on hardware.

### Play against the trained agent
```bash
python -m alphazero.play
```

### Play with a custom checkpoint
```bash
python -m alphazero.play --checkpoint checkpoints/model_iter_010.pt --simulations 200
```

---

## What to Expect During Training

| Iteration | Random Win Rate | Behaviour |
|-----------|----------------|-----------|
| 1–3 | ~50-60% | Model is essentially random; just starting to learn |
| 5–8 | ~70-80% | Learns basic tactics: take wins, block obvious threats |
| 10–15 | ~85-95% | Strong play; rarely loses to random |
| 15–25 | ~95-100% | Near-perfect; always draws against itself; never loses to random |

**Loss curves:** Policy loss starts high (~2.2, which is -log(1/9)) and drops as the network learns which moves are good. Value loss starts around ~0.3-0.5 and decreases as the network learns to predict outcomes.

**Signs something is wrong:**
- Win rate vs random *decreases* over iterations → value perspective bug
- Policy loss doesn't decrease → learning rate too low or data pipeline issue
- Agent makes seemingly random moves → MCTS not running enough simulations

---

## Further Reading

- [Mastering the Game of Go without Human Knowledge](https://www.nature.com/articles/nature24270) — AlphaGo Zero paper (2017)
- [A General Reinforcement Learning Algorithm that Masters Chess, Shogi, and Go](https://www.science.org/doi/10.1126/science.aar6404) — AlphaZero paper (2018)
- [Monte Carlo Tree Search: A Review](https://ieeexplore.ieee.org/document/6145622) — Comprehensive MCTS survey
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) — ResNet paper (the backbone architecture)

---

*Built for learning. Read the source — every critical line has a comment explaining why it's there.*
