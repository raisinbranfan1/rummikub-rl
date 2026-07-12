from .base import Agent
from .greedy_agent import GreedyAgent
from .random_agent import RandomAgent

AGENTS = {
    "random": RandomAgent,
    "greedy": GreedyAgent,
}


def make_agent(name: str, seed: int | None = None) -> Agent:
    try:
        cls = AGENTS[name]
    except KeyError:
        raise ValueError(f"unknown agent {name!r}; choices: {sorted(AGENTS)}") from None
    return cls(seed=seed)
