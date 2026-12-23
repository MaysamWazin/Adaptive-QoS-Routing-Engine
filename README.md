# Adaptive QoS Routing Engine

![CI](https://github.com/MaysamWazin/Adaptive-QoS-Routing-Engine/actions/workflows/ci.yml/badge.svg)

A desktop simulation tool for the **multi-constraint QoS routing problem**: find a path from S to D in a
250-node / 12,452-link network that balances **delay**, **reliability** and **resource usage** while respecting a
**bandwidth demand**. Three search approaches are implemented and compared against the exact optimum:

- **Genetic Algorithm** – random-walk initial paths, path-aware crossover, segment-reset mutation, fitness sharing
- **Ant Colony Optimization** – Ant System with elitist pheromone update, heuristic η = 1 / edge cost
- **Q-Learning** – tabular reinforcement learning with ε-greedy exploration (reward = −edge cost)

*Computer Networks course project (team of 8). The algorithms were required to work without shortest-path methods.*

## Cost model
For a path P with weights (w_d, w_r, w_b):

```
delay       = Σ link delay + Σ processing delay of intermediate nodes
reliability = Σ −log(link reliability) + Σ −log(node reliability)     (product of reliabilities → sum of logs)
resources   = Σ 1000 / link bandwidth
cost(P)     = w_d·delay + w_r·reliability + w_b·resources
```
Links with less capacity than the requested bandwidth are excluded (the demand is a hard constraint).

## Benchmark: how close do the heuristics get to the optimum?
Because the cost is additive along the path, the true optimum can be computed with Dijkstra on an adjusted
per-link weight. Dijkstra is **not** used by the routing algorithms – only as a reference in `benchmark.py`.

All 30 demand scenarios, equal weights, seed 0 (`python benchmark.py`):

| Algorithm | Valid paths | Found the optimum | Mean gap to optimum | Worst gap | Mean time |
|---|---|---|---|---|---|
| Genetic Algorithm | 30 / 30 | 12 | 26.4 % | 127.8 % | 3.0 s |
| Ant Colony Optimization | 30 / 30 | 7 | 45.9 % | 245.7 % | 1.9 s |
| **Q-Learning** | 30 / 30 | **17** | **4.7 %** | 37.1 % | 1.9 s |

### What this shows
- **Q-Learning** comes closest: learning per-node values propagates information about the whole route, so it
  finds the optimum in more than half the cases.
- **GA** suffers from random-walk initial paths that are long; crossover/mutation improve them only slowly.
- **ACO** with these parameters converges early to mediocre routes (pheromone dominates exploration).
- **Most important lesson:** for an *additive* cost, an exact algorithm is both optimal and orders of magnitude
  faster. Metaheuristics become worthwhile when the objective is not additive – e.g. bottleneck constraints,
  Pareto fronts over several objectives, or link states that change while routing.

## Run
```bash
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

python main.py                 # GUI: choose S, D, scenario, algorithm and weights, see the path on the graph
python benchmark.py            # compare algorithms with the optimum (≈ 4 minutes)
python benchmark.py --weights 0.6 0.2 0.2 --runs 3
pytest -q                      # unit tests (no GUI needed)
```

## Project structure
```
qos_core.py     graph loading, path metrics, GA / ACO / Q-Learning (no GUI dependencies)
main.py         PyQt5 desktop interface with matplotlib graph view
benchmark.py    optimality-gap evaluation against an exact reference
NodeData.csv / EdgeData.csv / DemandData.csv   network topology and 30 demand scenarios (';' separated)
tests/          unit tests on a small hand-made graph
```

## Possible extensions
- Tune ACO (β, ρ, number of ants) and GA (initial population from shorter random walks) using the benchmark.
- Dynamic scenarios: fail links during the simulation and measure how quickly each algorithm re-routes.
- Multi-objective version returning a Pareto front instead of a single weighted cost.
