"""Phase 6 (A2) tests: the repositioning rule (D10), interruptible moves, no leakage, frozen model."""
import hashlib
import json

import pytest

from src.allocation import MoveInfo, ResponderState, RouteCache, initial_states
from src.cost_model import edge_costs
from src.data_loader import load_city
from src.districts import demand_map, districts, waiting_nodes
from src.duty import on_duty
from src.forecasters import MODEL, make_forecaster
from src.incident_source import GENERATOR_DIR, GeneratorSource
from src.reposition import Repositioner, largest_remainder
from src.simulator import simulate
from src.validator import validate

CITY = load_city(GENERATOR_DIR / "city")
DM = demand_map(CITY)
WAITING = waiting_nodes(CITY)
ROUTES = RouteCache(CITY, edge_costs(CITY))
OF = districts(CITY)


class AllIn:
    """Test double: all demand of every vehicle type in district k; records what it receives."""

    def __init__(self, k: int) -> None:
        self.k, self.calls = k, []

    def predict(self, released, t):
        self.calls.append((t, max((i.timestamp for i in released), default=-1.0), len(released)))
        out = [0.0] * 18
        for vt in DM.vehicle_types:
            out[DM.cell(self.k, vt)] = 1.0
        return out


def test_largest_remainder() -> None:
    assert largest_remainder([1, 1, 1], 4) == [2, 1, 1]  # tie on remainder: lower index first
    assert largest_remainder([0.5, 0.3, 0.2], 3) == [1, 1, 1]  # quotas 1.5, 0.9, 0.6: remainders .9, .6 win
    assert largest_remainder([0.6, 0.3, 0.1], 3) == [2, 1, 0]  # quotas 1.8, 0.9, 0.3
    assert largest_remainder([0, 0], 3) == [0, 0]
    assert sum(largest_remainder([3.2, 0.1, 7.7, 1.0], 5)) == 5


def test_busy_off_duty_and_moving_units_never_move() -> None:
    t = 1000.0
    states = initial_states(CITY)
    on = [r.id for r in CITY.responders if on_duty(CITY.shifts, r.id, t)]
    off = [r.id for r in CITY.responders if not on_duty(CITY.shifts, r.id, t)]
    busy, moving = on[0], on[1]
    states[busy] = ResponderState(states[busy].location, t + 500)  # job in progress
    path = (states[moving].location,)
    states[moving] = ResponderState(states[moving].location, t + 200, MoveInfo(path, (t - 100,), 0))
    for k in range(6):
        moved = {m.responder_id for m in Repositioner(CITY, AllIn(k), DM, WAITING)(t, states, [], ROUTES)}
        assert not moved & ({busy, moving} | set(off)), k
    assert any(Repositioner(CITY, AllIn(k), DM, WAITING)(t, states, [], ROUTES) for k in range(6))


@pytest.mark.parametrize("k", range(6))
def test_all_demand_in_district_k(k: int) -> None:
    t = 1000.0
    states = initial_states(CITY)
    moves = {m.responder_id: m for m in Repositioner(CITY, AllIn(k), DM, WAITING)(t, states, [], ROUTES)}
    for r in CITY.responders:
        if not on_duty(CITY.shifts, r.id, t):
            continue
        here = states[r.id].location
        trip = ROUTES.route(here, WAITING[k])
        if r.id in moves:
            assert moves[r.id].path[-1] == WAITING[k] and moves[r.id].times[-1] - t <= 900 + 1e-9
        else:  # stays only if it is already in k or the trip is too long
            assert OF[here] == k or trip is None or trip[1] > 900, (r.id, here)


def test_forecaster_only_sees_released_incidents() -> None:
    spy = AllIn(3)
    simulate(CITY, source=GeneratorSource(42, "training", 0),
             reposition=Repositioner(CITY, spy, DM, WAITING))
    assert len(spy.calls) == 144  # every 300 s from 300 to 43200
    assert all(latest <= t for t, latest, _ in spy.calls)
    assert spy.calls[-1][2] == 420  # by the end of the day it has seen every incident, once released


def test_model_file_unchanged_and_moves_valid() -> None:
    before = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    hook = Repositioner(CITY, make_forecaster("mlp", DM), DM, WAITING)
    res = simulate(CITY, source=GeneratorSource(42, "training", 0), reposition=hook)
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == before  # frozen: byte-identical
    # the plan and the (partly shortened) moves pass the independent validator
    from run import plan_entries
    CITY_DAY = load_city(GENERATOR_DIR / "city")
    CITY_DAY.incidents = res.released
    plan = json.loads(json.dumps(plan_entries(res)))
    errors, _ = validate(plan, CITY_DAY, moves=json.loads(json.dumps(res.moves)))
    assert errors == []
    # every move that does not end at a waiting node was interrupted by a dispatch from that node
    cut = [m for m in res.moves if m["path"][-1] not in WAITING]
    assert cut
    for m in cut:
        assert any(a.responder_id == m["responder_id"] and a.start == m["arrival"]
                   and a.path[0] == m["path"][-1] for a in res.assignments), m
