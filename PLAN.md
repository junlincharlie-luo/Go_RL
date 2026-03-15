# AlphaGo Zero for 9x9 Go — Implementation Plan

## Context

Build a complete AlphaGo Zero–style reinforcement learning system for 9x9 Go from scratch. The repository currently has no Go or RL code. The system will use PyTorch and run on NVIDIA A100 80GB GPUs (SLURM gpu-ampere partition, nodes mc3-gpu-5-[1-3], 4 GPUs each). The goal is a self-play RL pipeline that learns to play 9x9 Go starting from zero human knowledge. Includes a GTP (Go Text Protocol) interface for interactive play with Go GUIs like Sabaki.

## Directory Structure

```
alphago_zero/
├── environment.yml
├── config/
│   └── default.yaml              # All hyperparameters
├── alphago_zero/
│   ├── go/
│   │   ├── board.py              # Board + rules (Union-Find groups, Zobrist hashing, ko/superko)
│   │   ├── game.py               # GameState (move history, turn, termination, board history)
│   │   └── test_go.py
│   ├── nn/
│   │   ├── features.py           # State → tensor (17 channels: 8 history × 2 colors + color plane)
│   │   ├── network.py            # ResNet dual-head (10 res blocks, 128 filters, ~3M params)
│   │   └── test_network.py
│   ├── mcts/
│   │   ├── node.py               # MCTS tree node (prior, visit count, value, UCB)
│   │   ├── mcts.py               # PUCT search, Dirichlet noise, temperature selection
│   │   └── test_mcts.py
│   ├── selfplay/
│   │   ├── player.py             # Self-play agent (MCTS + NN → game records)
│   │   ├── game_record.py        # (state, policy, value) storage
│   │   └── replay_buffer.py      # Fixed-size buffer with 8-fold symmetry augmentation
│   ├── training/
│   │   ├── trainer.py            # SGD training: L = MSE(value) + CE(policy), weight decay
│   │   └── checkpoint.py         # Save/load model + optimizer state
│   ├── evaluation/
│   │   └── evaluator.py          # Candidate vs best network matches
│   ├── gtp/
│   │   └── engine.py             # GTP interface for interactive play (works with Sabaki, etc.)
│   └── orchestrator.py           # Self-play → train → evaluate loop
├── scripts/
│   ├── setup_env.sh
│   ├── run_full_pipeline.py      # Main entry point
│   ├── run_selfplay.py
│   ├── run_training.py
│   ├── run_evaluate.py
│   └── play_gtp.py              # Launch GTP engine with trained model
├── slurm/
│   └── train.sbatch
└── tests/
    └── test_integration.py
```

## Implementation Steps

### Step 1: Environment + Config

- Create `environment.yml` (python 3.10, pytorch w/ CUDA, numpy, pyyaml, tensorboard, tqdm)
- Create `config/default.yaml` with all hyperparameters
- Create `scripts/setup_env.sh`

### Step 2: Go Engine (`go/board.py`, `go/game.py`)

**Board class (~300 lines):**
- `grid`: `np.ndarray (9,9)` — 0=empty, 1=black, 2=white
- Union-Find for connected groups, incremental liberty tracking
- Zobrist hashing (64-bit, precomputed random table, XOR updates)
- `play(point, color)` — place stone, capture, ko/superko check
- `get_legal_moves(color)` — iterate empty points + pass
- `score(komi)` — Chinese area scoring
- Simple ko via `ko_point`; positional superko via `history_hashes` set

**GameState class:**
- Wraps Board with move history, turn tracking, consecutive pass detection
- Maintains last 8 board states for NN input features
- `play(action)` → new state; `get_legal_actions()` → bool mask (82,)
- `get_canonical_board()` — flip colors if white to move

**Tests:** captures, ko, superko, suicide, scoring, random game to completion

### Step 3: Neural Network (`nn/network.py`, `nn/features.py`)

**Input encoding (17 channels):**
- Planes 0–7: current player's stones for last 8 time steps
- Planes 8–15: opponent's stones for last 8 time steps
- Plane 16: 1.0 if current player is black, else 0.0

**Architecture:**
```
Conv2d(17→128, 3×3) + BN + ReLU
10 × ResidualBlock(Conv+BN+ReLU+Conv+BN+skip+ReLU, 128 filters)
Policy head: Conv2d(128→2, 1×1) + BN + ReLU + Linear(162→82) + LogSoftmax
Value head:  Conv2d(128→1, 1×1) + BN + ReLU + Linear(81→128) + ReLU + Linear(128→1) + Tanh
```

**Tests:** output shapes, value range, gradient flow, single-example overfit

### Step 4: MCTS (`mcts/node.py`, `mcts/mcts.py`)

**MCTSNode:** prior, visit_count, total_value, children dict, UCB via PUCT formula

**MCTS search (400 simulations per move):**
1. Select: traverse tree by max UCB
2. Expand + Evaluate: NN inference at leaf, create children with prior = policy[a] (masked to legal moves)
3. Backup: propagate value, negate at each level

**Root enhancements:**
- Dirichlet noise: `P = 0.75·P_nn + 0.25·Dir(0.15)` at root
- Temperature: τ=1 for first 15 moves, τ→0 after (deterministic)
- Tree reuse between moves

**Tests:** visit distribution, legality, determinism at τ=0, performance (<2s for 400 sims)

### Step 5: Self-Play + Replay Buffer

**SelfPlayAgent:** plays full game using MCTS, collects (state, π, z) triples
**ReplayBuffer (100K positions):**
- 8-fold augmentation (D4 symmetry: 4 rotations × 2 reflections)
- Policy vector reshaped to (9,9), transformed, re-flattened; pass prob unchanged
- Uniform random sampling for training batches

### Step 6: Training Loop

- SGD with momentum=0.9, weight_decay=1e-4
- LR schedule: 0.01 → 0.001 at 100K steps → 0.0001 at 300K steps
- Loss = MSE(value) + CE(policy)
- Batch size 256, 1000 steps per iteration
- Checkpoint save/load

### Step 7: Evaluation + Orchestrator

**Evaluator:** 50 games, candidate vs best, alternating colors, τ=0, 200 MCTS sims
- Update best model if win rate > 55%

**Orchestrator loop:**
1. Self-play: 100 games with best network → replay buffer
2. Train: 1000 steps from buffer
3. Evaluate: candidate vs best → update if better
4. Repeat

### Step 8: GTP Interface (`gtp/engine.py`)

Implement GTP v2 protocol for interactive play:
- Commands: `protocol_version`, `name`, `version`, `known_command`, `list_commands`, `boardsize`, `clear_board`, `komi`, `play`, `genmove`, `quit`, `showboard`
- `genmove` runs MCTS with the trained network and returns the best move
- `scripts/play_gtp.py`: loads a checkpoint and starts the GTP engine on stdin/stdout
- Compatible with Sabaki, GoGui, and other GTP-compatible frontends

### Step 9: SLURM Integration

- `slurm/train.sbatch`: 1 A100 GPU, 8 CPUs, 32GB RAM, 48h time limit
- TensorBoard logging for monitoring

## Key Hyperparameters

| Parameter | Value |
|---|---|
| Board size | 9×9, komi 7.5 |
| Residual blocks / filters | 10 / 128 |
| MCTS simulations | 400 (200 for eval) |
| c_puct | 1.5 |
| Dirichlet α / ε | 0.15 / 0.25 |
| Replay buffer | 100K positions |
| Games per iteration | 100 |
| Training steps per iter | 1000 |
| Batch size | 256 |
| LR | 0.01 → 0.001 → 0.0001 |

## Verification

1. **Go engine:** Unit tests for captures, ko, superko, suicide, scoring, random games
2. **Network:** Shape tests, gradient flow, single-example overfit
3. **MCTS:** Legal moves only, visit count distribution, deterministic at τ=0
4. **Integration:** Run 2 full iterations with small config (5 games, 50 sims, 10 train steps) — verify no crashes, checkpoints saved, loss decreasing
5. **Full run:** Launch on SLURM, monitor TensorBoard (policy loss, value loss, game length, eval win rates)

## Expected Timeline

- Per iteration: ~2–3 hours on single Ampere GPU
- Meaningful play: ~50–100 iterations (4–12 days)
