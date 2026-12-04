"""homeguard.simulator — scripted multi-camera event simulation."""

from homeguard.simulator.scenario import (
    EventSimulator,
    Scenario,
    ScenarioStep,
    build_benign_traffic_scenario,
    build_burglary_scenario,
)

__all__ = [
    "EventSimulator",
    "Scenario",
    "ScenarioStep",
    "build_burglary_scenario",
    "build_benign_traffic_scenario",
]
