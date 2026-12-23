import math

import networkx as nx
import pytest

import benchmark
from qos_core import aco_find_path, ga_find_path, path_metrics, q_learning_path, total_cost

W = (1 / 3, 1 / 3, 1 / 3)


@pytest.fixture
def small_graph():
    """Two routes from 0 to 3: a fast one through 1 and a slow, unreliable one through 2."""
    G = nx.Graph()
    for n in range(4):
        G.add_node(n, proc_delay=1.0, reliability=0.99)
    G.add_edge(0, 1, delay=2, bandwidth=1000, reliability=0.99)
    G.add_edge(1, 3, delay=2, bandwidth=1000, reliability=0.99)
    G.add_edge(0, 2, delay=20, bandwidth=100, reliability=0.90)
    G.add_edge(2, 3, delay=20, bandwidth=100, reliability=0.90)
    return G


def test_path_metrics(small_graph):
    delay, rel, res = path_metrics(small_graph, [0, 1, 3])
    assert delay == pytest.approx(2 + 2 + 1.0)            # edges + processing delay of node 1 only
    assert rel == pytest.approx(-2 * math.log(0.99) - 3 * math.log(0.99))
    assert res == pytest.approx(2 * 1000 / 1000)


def test_optimal_reference(small_graph):
    path, cost = benchmark.optimal_path(small_graph, 0, 3, W, demand=0)
    assert path == [0, 1, 3]
    assert cost == pytest.approx(total_cost(*path_metrics(small_graph, [0, 1, 3]), W))


def test_bandwidth_constraint(small_graph):
    # demand 500 Mbps: only the high-capacity route is feasible
    assert benchmark.optimal_path(small_graph, 0, 3, W, demand=500)[0] == [0, 1, 3]
    assert benchmark.optimal_path(small_graph, 0, 3, W, demand=5000)[0] is None


@pytest.mark.parametrize("algo", [ga_find_path, aco_find_path, q_learning_path])
def test_algorithms_find_the_best_route_on_a_small_graph(small_graph, algo):
    path, metrics = algo(small_graph, 0, 3, w=W, demand=0, seed=0)
    assert benchmark.is_valid(small_graph, path, 0, 3, 0)
    assert path == [0, 1, 3]
