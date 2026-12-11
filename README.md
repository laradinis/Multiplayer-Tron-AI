
# Multiplayer Tron AI Agents

This project explores the development and evaluation of autonomous AI agents for **multiplayer Tron**, a strategy game in which players navigate a grid while leaving permanent trails that become obstacles.

The main objective is to develop agents capable of surviving as long as possible and achieving the best possible ranking by making decisions based on available space, territory, mobility and the actions of opponents.

The project was developed as part of **LIACD 2026/27 – Project 2** at the Faculty of Sciences of the University of Porto (FCUP).

## Project Overview

The project investigates several approaches to decision-making in multiplayer Tron. Different agent architectures were implemented, optimized and compared through local tournaments and official competition runs.

The developed agents range from heuristic strategies based on spatial analysis to search algorithms and neural networks.

The final submitted agent is **Super Max**, which combines useful-space evaluation with adversarial search to improve decision-making when opponents are nearby.

## Methodology

**Flood Fill:** Uses connectivity search to estimate the free space reachable from a candidate move. The project includes the original version, Flood Fill+ with a two-move evaluation, and Flood Fill++ with directional DFS and backtracking to assess mobility and survival potential.

**Voronoi:** Estimates territorial advantage by assigning free cells to the player that can reach them first. Voronoi+ adds mobility and future-reachability metrics, while Voronoi++ also evaluates possible responses from nearby opponents.

**Minimax:** Searches future move sequences under a paranoid assumption, treating opponents as cooperating against the current player. It uses alpha-beta pruning and iterative deepening to find stronger moves within a time limit.

**Hybrid Agent:** Combines Minimax during competitive situations with a dedicated endgame strategy when the player becomes isolated.

**Monte Carlo Tree Search (MCTS):** Explores possible future game states through simulations and uses the UCT selection strategy. Several rollout heuristics and search configurations were evaluated.

**Neural Networks:** Convolutional neural networks were trained through imitation learning to predict moves and estimate game outcomes. Training data was generated from local tournaments and official competition runs.

**Super Family:** Builds on territory evaluation and useful-space estimation. It uses articulation points, room decomposition and board parity to estimate how much of a region can actually be traversed. Super Max extends this approach with Minimax search and alpha-beta pruning when an opponent is nearby.

## Final Agent

The submitted agent is implemented in `play.py` and uses **Super Max**, defined in `agents/super_max.py`.

Super Max combines two main ideas:

- **Useful-space evaluation:** Estimates the area that can realistically be traversed, accounting for articulation points, connected rooms and parity.
- **Adversarial search:** When an opponent is within a defined distance, uses Minimax with alpha-beta pruning and iterative deepening to evaluate the opponent's most dangerous response.

When no opponent is nearby, the agent selects moves based on useful-space evaluation. A safe fallback move is provided in case of an execution error.

## Final Tournament

The final local tournament compared **17 agents across 215 games**, covering the different approaches developed during the project.

The four highest average rankings were achieved by agents from the Super family:

| Agent | Average Ranking | Win Rate |
|---|---:|---:|
| Super Max 2 | 4.68 ± 0.46 | 15.8% |
| Super Max | 5.00 ± 0.49 | 14.4% |
| Super Max 3 | 5.03 ± 0.45 | 18.1% |
| Super | 5.27 ± 0.55 | 15.8% |

A lower average ranking indicates a better result.

Although Super Max 2 achieved the best average ranking in the local final tournament, **Super Max** was selected for submission because its behaviour had already been evaluated in official competition runs.

Further details, experimental results and limitations are available in `relatorio.pdf`.

## Project Structure

| Directory / File | Description |
|---|---|
| `play.py` | Entry point for the submitted Super Max agent. |
| `agents/` | Implementations of the different agent families, including Flood Fill, Voronoi, Minimax, MCTS, neural networks and Super. |
| `tron/` | Shared game logic, board geometry, spatial analysis, useful-space evaluation, search algorithms and neural network weights. |
| `engine/` | Local game engine, tournament execution, replay support and result handling. |
| `experiencias/` | Experiments and parameter optimization for Flood Fill, Minimax, MCTS and Super agents. |
| `training/` | Dataset generation, neural network model definition and imitation-learning training scripts. |
| `tools/` | Tournament analysis, agent comparisons, diagnostics and official game replay tools. |
| `tests/` | Tests for neural network features. |
| `results/` | CSV summaries and other outputs from experiments and tournaments. |
| `transcripts/` | Transcripts from official competition runs. |
| `relatorio.pdf` | Final project report, including methodology, results and limitations. |

## Installation

The project requires **Python 3.10 or later**.

Install the required dependencies:

```bash
pip install numpy torch pygame
```

- `numpy` is required for the submitted agent and local tournament tools.
- `torch` is required for neural network agents, training and MCTS configurations that use neural networks.
- `pygame` is required to visualize game replays.

Run commands from the project root directory.

## Running the Project

### Submitted Agent

The official game engine imports `play.py` and calls the following function on each turn:

```python
play(board, position, opponent_heads)
```

The function returns one of the legal movement commands:

```python
"forward"
"left"
"right"
```

### Run a Local Tournament

Run the local tournament configured in `engine/tournament.py`:

```bash
python -m engine.tournament
```

### Replay Official Games

Official competition transcripts are stored in `transcripts/`.

For example:

```bash
python -m tools.replay_transcript transcripts/2026-12-05/08.txt
```

To display only the race information without opening the replay window:

```bash
python -m tools.replay_transcript transcripts/2026-12-05/08.txt --info
```

During a replay:

- `Space`: Pause or resume.
- `Left` / `Right`: Move backward or forward by one turn.
- `Up` / `Down`: Increase or decrease playback speed.
- `T`: Change the visual theme.
- `Esc`: Exit the replay.

### Analyze the Final Tournament

To combine and analyze the final tournament results:

```bash
python -m tools.analise_final
```

The analysis generates the consolidated results in `results/torneio/resumo_final.csv`.

### Run Experiments

The following scripts reproduce the main optimization and evaluation experiments:

| Command | Description |
|---|---|
| `python -m experiencias.floodfill_torneio` | Flood Fill++ parameter optimization. |
| `python -m experiencias.minimax_testes` | Minimax parameter evaluation tournament. |
| `python -m experiencias.mcts_testes` | MCTS parameter evaluation tournament. |
| `python -m experiencias.mcts_heuristicas` | Evaluation of MCTS heuristics and rollout strategies. |
| `python -m experiencias.super_ablacao` | Comparison of different Super family versions. |
| `python -m tools.analise_super` | Comparison of Super family agents across local tournaments. |

To compare two agents game by game:

```bash
python -m tools.comparar "Super Max" "Super"
```

### Train Neural Networks

Pre-trained model weights are included in `tron/weights/`, so training is not required to run the available agents.

To generate imitation-learning data and train a model:

```bash
python -m training.dados_jogos --fontes results/jogos_* transcripts/2026-* --keep 0.08 --out data/todos
python -m training.train_imitation --data data/todos --out models/rede.pt --epochs 15
```

### Run Tests

Run the feature tests with:

```bash
python tests/test_features.py
```

## Technologies & Tools

- Python
- NumPy
- PyTorch
- Pygame
- Breadth-First Search (BFS)
- Depth-First Search (DFS)
- Flood Fill
- Voronoi Diagrams
- Minimax
- Alpha-Beta Pruning
- Iterative Deepening
- Monte Carlo Tree Search (MCTS)
- UCT
- Convolutional Neural Networks
- Imitation Learning
- Tournament Evaluation

## Authors

- Beatriz Vieira
- Guilherme Rodrigues
- Lara Dinis
- Miguel Ribeiro

Faculty of Sciences, University of Porto (FCUP).
