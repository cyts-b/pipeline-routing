"""Shared loaders for the reference test data."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

DATA = Path(__file__).parent / "data"


def graph_from_record(rec: dict) -> nx.Graph:
    """Candidate graph from a JSON network record (nodes with x, y, supply; edges with lengths)."""
    g = nx.Graph()
    for n in rec["nodes"]:
        g.add_node(n["id"], x=n["x"], y=n["y"], supply=n["supply"])
    for e in rec["edges"]:
        g.add_edge(
            e["u"],
            e["v"],
            length=e["length"],
            euclidean=e["euclidean"],
            routing_weight=e["routing_weight"],
        )
    return g


def edge_set(edges) -> list[tuple]:
    return sorted(tuple(sorted(e)) for e in edges)


def _load(name: str) -> list[dict]:
    return json.loads((DATA / name).read_text())["networks"]


@pytest.fixture(scope="session")
def reference_networks() -> list[dict]:
    return _load("reference_networks.json")


@pytest.fixture(scope="session")
def reference_networks_b() -> list[dict]:
    return _load("reference_networks_b.json")
