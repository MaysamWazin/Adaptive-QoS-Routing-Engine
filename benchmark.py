#!/usr/bin/env python3
"""Compare GA, ACO and Q-Learning against the exact optimum on every demand scenario.

The weighted QoS cost is additive along a path, so the true optimum can be computed with
Dijkstra on a per-edge weight that also includes node processing delay and node reliability.
Dijkstra is NOT used by the routing algorithms themselves (that was the assignment rule);
it is used here only as a reference to measure how close the heuristics get.

    python benchmark.py                 # all scenarios, equal weights
    python benchmark.py --weights 0.6 0.2 0.2 --runs 3
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from pathlib import Path

import networkx as nx

from qos_core import aco_find_path, ga_find_path, load_graph_and_demands, path_metrics, q_learning_path, total_cost

DATA = Path(__file__).resolve().parent
ALGORITHMS = {"GA": ga_find_path, "ACO": aco_find_path, "Q-Learning": q_learning_path}


def feasible_subgraph(G: nx.Graph, demand: float) -> nx.Graph:
    """Links with less capacity than the demand cannot carry the flow."""
    H = nx.Graph()
    H.add_nodes_from(G.nodes(data=True))
    H.add_edges_from((u, v, d) for u, v, d in G.edges(data=True) if d["bandwidth"] >= demand)
    return H


def optimal_path(G: nx.Graph, S: int, D: int, w, demand: float):
    H = feasible_subgraph(G, demand)

    def weight(u, v, d):
        # moving onto node v: edge delay + v's processing delay (unless v is the destination),
        # edge and v reliability cost, edge resource cost. Dijkstra on an undirected graph calls
        # weight(u, v) in the travel direction, which is what we need here.
        delay = d["delay"] + (H.nodes[v]["proc_delay"] if v != D else 0.0)
        rel = -math.log(d["reliability"]) - math.log(H.nodes[v]["reliability"])
        res = 1000.0 / d["bandwidth"]
        return w[0] * delay + w[1] * rel + w[2] * res

    try:
        path = nx.dijkstra_path(H, S, D, weight=weight)
    except nx.NetworkXNoPath:
        return None, math.inf
    return path, total_cost(*path_metrics(G, path), w)


def is_valid(G: nx.Graph, path, S, D, demand) -> bool:
    if not path or path[0] != S or path[-1] != D or len(set(path)) != len(path):
        return False
    return all(G.has_edge(a, b) and G.edges[a, b]["bandwidth"] >= demand for a, b in zip(path, path[1:]))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", nargs=3, type=float, default=[1 / 3, 1 / 3, 1 / 3], metavar=("DELAY", "REL", "RES"))
    p.add_argument("--runs", type=int, default=1, help="random seeds per scenario")
    p.add_argument("--limit", type=int, default=0, help="only the first N scenarios")
    args = p.parse_args(argv)
    w = tuple(args.weights)

    G, demands = load_graph_and_demands(DATA / "NodeData.csv", DATA / "EdgeData.csv", DATA / "DemandData.csv")
    if args.limit:
        demands = demands[: args.limit]
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} links. Scenarios: {len(demands)}, "
          f"weights={tuple(round(x, 2) for x in w)}, runs={args.runs}\n")

    stats = {name: {"gap": [], "optimal": 0, "valid": 0, "time": []} for name in ALGORITHMS}
    total = 0
    for S, D, demand in demands:
        _, best = optimal_path(G, S, D, w, demand)
        if math.isinf(best):
            continue
        for seed in range(args.runs):
            total += 1
            for name, fn in ALGORITHMS.items():
                t0 = time.perf_counter()
                path, metrics = fn(G, S, D, w=w, demand=demand, seed=seed)
                stats[name]["time"].append(time.perf_counter() - t0)
                if not is_valid(G, path, S, D, demand):
                    continue
                cost = total_cost(*metrics, w)
                stats[name]["valid"] += 1
                stats[name]["gap"].append(100 * (cost - best) / best)
                stats[name]["optimal"] += cost <= best * (1 + 1e-9)

    print(f"{'Algorithm':<12}{'valid paths':>13}{'optimal':>10}{'mean gap %':>12}{'worst gap %':>13}{'mean time s':>13}")
    for name, s in stats.items():
        gaps = s["gap"] or [math.nan]
        print(f"{name:<12}{s['valid']:>7}/{total:<5}{s['optimal']:>10}{statistics.mean(gaps):>12.2f}"
              f"{max(gaps):>13.2f}{statistics.mean(s['time']):>13.2f}")
    print("\ngap = how much more expensive than the optimal path (0% = found the optimum).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
