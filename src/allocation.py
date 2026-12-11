"""@brief Phase 5 (A1) + Phase 2 (A2): responder allocation as a CSP over TEAMS, solved per round
(Notes 2: backtracking, MRV, forward checking) with branch and bound on a lexicographic objective.

One round = the incidents that become known at time `now` (no clairvoyance).
  - Variables : this round's incidents.
  - Values    : TEAMS = minimal covers of the incident's required skills (D1, D2) by responders that
                have a valid dispatch option (on duty at the start, reachable; D4, D5). A single-skill
                incident has one-member teams, so the A1 behaviour is a special case.
  - Hard      : skills covered, reachability, duty at the start (D4), one job at a time (queueing:
                the next job starts when the previous one finishes, at its location), and every
                member must finish before its next shift starts (D5).
  - Soft      : deadlines. Late help is better than no help, so lateness is a PENALTY, never a
                reason to fail a branch.
  - Objective : lexicographic (D3) (1) Σ priority weight of LATE incidents, (2) Σ team sizes (never
                send two units when one is on time), (3) Σ (team arrival - timestamp).

Team arrival = the LATEST member arrival ("all skills on scene"); the work starts then and every
member is busy until finish = team arrival + time_required, and then stands at the incident (D1).

Because the assignment order also fixes the job order of a shared responder, MRV here affects the
QUALITY of the solution, not only the speed (in a classical CSP variable order only changes speed).
Without MRV (plain id order) medium t=0 gets worse: R10 does I2 before I3, and the Critical I3
arrives late at 41.6 s (late weight 8 instead of 4).

@note Limitation: the jobs of one responder are done in the order the search assigns them, and the
search order is fixed by MRV, so the CSP is not exhaustive over every job order.
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from src.cost_model import EdgeCost
from src.data_loader import Edge, Incident, Scenario
from src.duty import next_shift_start, shift_containing
from src.search import astar

WEIGHTS: dict[str, int] = {"Critical": 8, "High": 4, "Medium": 2, "Low": 1}
NODE_LIMIT = 100_000

Objective = tuple[float, int, float]  # (late weight, total team size, total response time)
NO_PLAN: Objective = (math.inf, 0, math.inf)  # worse than any real plan (late weight inf)


@dataclass(frozen=True)
class MoveInfo:
    """@brief A repositioning move in progress (D10), so that a dispatch can interrupt it.

    @par Fields
    - path: the move's route, from where the unit was to the waiting node.
    - times: the time at which the unit reaches each node of path (times[0] = the move's start).
    - index: position of the move in the simulation's moves list (to shorten it when interrupted).
    """
    path: tuple[str, ...]
    times: tuple[float, ...]
    index: int


@dataclass(frozen=True)
class ResponderState:
    """@brief Where a responder is and when it can start its next job.

    @par Fields
    - location: node id (start location, or the location of its last incident).
    - free_at: absolute time (s) at which the responder can start a new job; also the end of its
      last activity, which D5 compares with the start of the shift a new job falls in.
    - move: the repositioning move that put it here (location = waiting node, free_at = arrival),
      or None. While now < free_at the move is still under way and can be interrupted (D10).
    """
    location: str
    free_at: float  # absolute time (s) at which the responder can start a new job
    move: MoveInfo | None = None  # set while a repositioning move is (or was last) under way


@dataclass(frozen=True)
class Assignment:
    """@brief One responder assigned to one incident (a team gives one Assignment per member).

    @par Fields
    - responder_id, incident_id: the pair (team members share the incident_id).
    - path: route from the responder's location to the incident.
    - start: time the responder leaves (the plan's "time").
    - arrival: this member's own arrival = start + expected travel time.
    - finish: team arrival + time_required; the responder is then free at the incident location.
    - late: team arrival > deadline.
    - team_arrival: arrival of the LAST member (all skills on scene); defaults to arrival.
    """
    responder_id: str
    incident_id: str
    path: tuple[str, ...]
    start: float  # = the plan's "time": when the responder leaves
    arrival: float  # this member's own arrival
    finish: float  # team arrival + time_required; the responder is then free at the incident
    late: bool  # team arrival > deadline
    team_arrival: float | None = None  # None -> same as arrival (single-member team)

    def __post_init__(self) -> None:
        """@brief A single-member team arrives when its only member arrives."""
        if self.team_arrival is None:
            object.__setattr__(self, "team_arrival", self.arrival)


@dataclass(frozen=True)
class AllocationStats:
    """@brief Search statistics of one round.

    @par Fields
    - nodes: teams tried (search nodes).
    - hit_limit: True if the node limit was reached (best solution found so far returned).
    - late_weight: Σ priority weights of late (or forced-missed) incidents of the chosen plan.
    - response_time: Σ (team arrival - timestamp) of the chosen plan.
    - team_size: Σ team sizes of the chosen plan.
    - shared_responder: at the start of the round, one responder appeared in teams of two different
      incidents (the case where the MRV job order can make the CSP miss the optimum).
    """
    nodes: int  # teams tried (search nodes)
    hit_limit: bool  # True -> node limit reached, best solution found so far returned
    late_weight: float
    response_time: float
    team_size: int = 0
    shared_responder: bool = False


AllocationResult = tuple[list[Assignment], list[str], dict[str, ResponderState], AllocationStats]


def id_key(identifier: str) -> tuple[str, int]:
    """@brief Natural sort key for ids, so I2 sorts before I10.
    @param identifier An id such as "I10" or "R2".
    @return (prefix, number), or (identifier, 0) if it has no number.
    """
    m = re.fullmatch(r"(\D*)(\d+)", identifier)
    return (m.group(1), int(m.group(2))) if m else (identifier, 0)


def location_at(scenario: Scenario, base: str, rid: str, st: ResponderState, t: float) -> str:
    """@brief Where a responder that is not moving is at time t (shared by dispatch and repositioning).

    D5: if t lies in a shift that began after the responder's last activity ended (free_at), it is
    back at its base; otherwise it is where its last job or move ended.
    @param scenario The scenario (shifts).
    @param base The responder's start_location.
    @param rid Responder id.
    @param st Its state.
    @param t Time (s).
    @return Node id.
    """
    shift = shift_containing(scenario.shifts, rid, t)
    return base if shift is not None and shift[0] > st.free_at else st.location


def initial_states(scenario: Scenario) -> dict[str, ResponderState]:
    """@brief Responder states at t = 0: start location and time_until_available.
    @param scenario The scenario.
    @return Responder id -> ResponderState.
    """
    return {r.id: ResponderState(r.start_location, r.time_until_available) for r in scenario.responders}


class RouteCache:
    """@brief A* results keyed by (from, to), shared by every round of one simulation (D8).

    Edge costs are static for the whole day (A1 decision 3), so a route never changes and computing
    it once per simulation is enough (A1 recomputed the cache every round).
    """

    def __init__(self, scenario: Scenario, costs: dict[Edge, EdgeCost]) -> None:
        """@brief Create an empty cache for one scenario and its (static) edge costs.
        @param scenario The scenario.
        @param costs Edge costs.
        """
        self.scenario = scenario
        self.costs = costs
        self._routes: dict[tuple[str, str], tuple[list[str], float] | None] = {}

    def route(self, a: str, b: str) -> tuple[list[str], float] | None:
        """@brief Cached A* route from a to b.
        @param a Start node id.
        @param b Goal node id.
        @return (path, travel time in s), or None if unreachable.
        """
        if (a, b) not in self._routes:
            res = astar(self.scenario, self.costs, a, b)
            self._routes[(a, b)] = None if res is None else (res[0], res[1])
        return self._routes[(a, b)]


@dataclass(frozen=True)
class DispatchOption:
    """@brief How one responder would travel to one incident if it were sent at time `now`.

    @par Fields
    - responder_id: the responder.
    - start: departure time = max(now, free_at); lies inside one of its shifts (D4).
    - location: where it departs from (its base after a shift change, D5).
    - path: A* route from location to the incident.
    - arrival: start + expected travel time.
    """
    responder_id: str
    start: float
    location: str
    path: tuple[str, ...]
    arrival: float


@dataclass(frozen=True)
class Team:
    """@brief A value of the CSP: a minimal cover of an incident's skills, with its timing (D1).

    @par Fields
    - members: one DispatchOption per member, in responder id order.
    - arrival: team arrival = the latest member arrival (all skills on scene).
    - finish: arrival + time_required; every member is busy until then.
    - late: arrival > deadline.
    """
    members: tuple[DispatchOption, ...]
    arrival: float
    finish: float
    late: bool

    @property
    def size(self) -> int:
        """@brief Number of members (the second objective, D3).
        @return len(members).
        """
        return len(self.members)

    def sort_key(self) -> tuple:
        """@brief Value order in the search: smaller team, earlier arrival, then responder ids.

        For one-member teams this is (arrival, responder id), exactly the A1 order.
        @return The sort key.
        """
        return (self.size, self.arrival, tuple(id_key(m.responder_id) for m in self.members))


def minimal_covers(
    required: frozenset[str], candidates: Sequence[tuple[str, frozenset[str]]]
) -> list[tuple[str, ...]]:
    """@brief All minimal covers of the required skills (D2).

    A cover is a set of responders whose capabilities together contain every required skill. It is
    MINIMAL if every member adds a skill that the others do not cover, so no member is redundant;
    such a team never has more members than there are required skills.
    @param required The incident's required skills K.
    @param candidates (responder id, capabilities) of the responders that may be used, in order.
    @return Tuples of responder ids (in candidate order), smallest teams first.
    """
    useful = [(rid, caps & required) for rid, caps in candidates if caps & required]
    covers: list[tuple[str, ...]] = []
    for size in range(1, len(required) + 1):
        for combo in combinations(useful, size):
            if frozenset().union(*(skills for _, skills in combo)) != required:
                continue  # not a cover
            redundant = any(
                frozenset().union(*(s for j, (_, s) in enumerate(combo) if j != k)) == required
                for k in range(size)
            )
            if not redundant:  # every member adds a skill nobody else in the team has
                covers.append(tuple(rid for rid, _ in combo))
    return covers


class _Planner:
    """@brief Dispatch options and teams for one round; shared by the CSP and the greedy baseline."""

    def __init__(self, scenario: Scenario, routes: RouteCache, now: float) -> None:
        """@brief Create a planner for the round at time `now`.
        @param scenario The scenario.
        @param routes The simulation's route cache.
        @param now Time of the round (s).
        """
        self.scenario = scenario
        self.routes = routes
        self.now = now
        self.base = {r.id: r.start_location for r in scenario.responders}
        self.caps = {r.id: r.capabilities for r in scenario.responders}

    def option(self, inc: Incident, rid: str, st: ResponderState) -> DispatchOption | None:
        """@brief THE dispatch option of responder rid (in state st) for an incident (D4, D5).

        start = max(now, free_at) (queueing); allowed only if start lies inside a shift (D4). If that
        shift began after the responder's last activity (free_at), it starts from its base (D5),
        otherwise from where it is. A unit that is still MOVING starts from the next node on its move
        path, at the time it reaches that node (D10). arrival = start + A* time.
        @param inc The incident.
        @param rid The responder id.
        @param st The responder's current state in this branch.
        @return The DispatchOption, or None if off duty at the start or unable to reach the incident.
        """
        if st.move is not None and self.now < st.free_at:
            # D10: interrupt the move: leave from the NEXT node on the move path, when it gets there.
            k = next(i for i, tm in enumerate(st.move.times) if tm >= self.now)
            start, location = st.move.times[k], st.move.path[k]
            if shift_containing(self.scenario.shifts, rid, start) is None:
                return None
        else:
            start = max(self.now, st.free_at)  # wait until the responder is free (queueing)
            shift = shift_containing(self.scenario.shifts, rid, start)
            if shift is None:  # D4: a job may only START while the responder is on duty
                return None
            location = location_at(self.scenario, self.base[rid], rid, st, start)  # D5: new shift -> base
        r = self.routes.route(location, inc.location)
        if r is None:
            return None
        path, travel = r
        return DispatchOption(rid, start, location, tuple(path), start + travel)

    def team(self, inc: Incident, members: Sequence[DispatchOption]) -> Team | None:
        """@brief Combine member options into a Team (D1), or None if a member breaks D5.
        @param inc The incident.
        @param members The members' dispatch options.
        @return The Team, or None if some member's next shift starts before the team finishes.
        """
        arrival = max(m.arrival for m in members)  # all skills on scene
        finish = arrival + inc.time_required  # every member is busy until the work is done
        for m in members:  # D5: a member must be done before its next shift starts
            nxt = next_shift_start(self.scenario.shifts, m.responder_id, m.start)
            if nxt is not None and finish >= nxt:
                return None
        return Team(tuple(members), arrival, finish, arrival > inc.deadline)

    def teams(self, inc: Incident, sts: dict[str, ResponderState]) -> list[Team]:
        """@brief All valid teams for an incident in a branch, in search order (Team.sort_key).
        @param inc The incident.
        @param sts Responder states in this branch.
        @return The teams (empty: nobody can serve it right now).
        """
        opts = {r.id: o for r in self.scenario.responders
                if r.capabilities & inc.required_skills
                and (o := self.option(inc, r.id, sts[r.id])) is not None}
        covers = minimal_covers(inc.required_skills, [(rid, self.caps[rid]) for rid in opts])
        found = [t for c in covers if (t := self.team(inc, [opts[rid] for rid in c])) is not None]
        return sorted(found, key=Team.sort_key)


def shares_a_responder(teams_per_incident: Sequence[Sequence[Team]]) -> bool:
    """@brief Whether one responder appears in the teams of two different incidents.
    @param teams_per_incident For each incident of a round, its teams.
    @return True if two incidents compete for a responder.
    """
    seen: set[str] = set()
    for teams in teams_per_incident:
        members = {m.responder_id for t in teams for m in t.members}
        if seen & members:
            return True
        seen |= members
    return False


def _apply(states: dict[str, ResponderState], team: Team, location: str) -> dict[str, ResponderState]:
    """@brief New states after a team is sent: every member waits at the incident until `finish` (D1).
    @param states Current responder states.
    @param team The team.
    @param location The incident location.
    @return A new state dict (the input is not modified).
    """
    return {**states, **{m.responder_id: ResponderState(location, team.finish) for m in team.members}}


def _assignments(inc: Incident, team: Team) -> list[Assignment]:
    """@brief One Assignment per team member (own path, own start, shared incident id and finish).
    @param inc The incident.
    @param team The chosen team.
    @return The members' assignments.
    """
    return [Assignment(m.responder_id, inc.id, m.path, m.start, m.arrival, team.finish, team.late,
                       team.arrival) for m in team.members]


def _final_states(states: dict[str, ResponderState], assignments: list[Assignment],
                  incidents: Sequence[Incident]) -> dict[str, ResponderState]:
    """@brief Responder states after the round: each responder at its last incident, free at its finish.
    @param states States at the start of the round.
    @param assignments The round's assignments.
    @param incidents The round's incidents.
    @return The new states.
    """
    new_states = dict(states)
    by_id = {i.id: i for i in incidents}
    for a in sorted(assignments, key=lambda a: a.start):
        new_states[a.responder_id] = ResponderState(by_id[a.incident_id].location, a.finish)
    return new_states


def allocate(
    scenario: Scenario,
    costs: dict[Edge, EdgeCost],
    now: float,
    incidents: Sequence[Incident],
    states: dict[str, ResponderState],
    node_limit: int = NODE_LIMIT,
    prune: bool = True,
    routes: RouteCache | None = None,
) -> AllocationResult:
    """@brief Solve ONE round with backtracking + MRV + forward checking + branch and bound over teams.

    Forward checking (Notes 2), adapted to soft deadlines: instead of pruning domains, it recomputes
    every remaining incident's ON-TIME teams after each choice. An empty set does not fail the
    branch: its weight is added to a lower bound, and the branch is pruned when
    (bound, team size so far, response time so far) ≥ the best plan found (lexicographically).
    @param scenario The scenario.
    @param costs Edge costs.
    @param now Time of the round (s).
    @param incidents The incidents that become known at `now`.
    @param states Responder states at the start of the round.
    @param node_limit Maximum search nodes; if hit, the best plan found so far is used (or greedy if
           no complete plan was found yet).
    @param prune False switches branch and bound off (same answer, more nodes); used by tests only.
    @param routes The simulation's RouteCache (D8); a new one is made if None.
    @return (assignments, unhandled incident ids, new responder states, AllocationStats).
    """
    routes = routes or RouteCache(scenario, costs)
    planner = _Planner(scenario, routes, now)
    # Unary constraints at the start of the round: no valid team at all -> unhandled this round.
    start_teams = {i.id: planner.teams(i, states) for i in incidents}
    unhandled = sorted((i.id for i in incidents if not start_teams[i.id]), key=id_key)
    variables = [i for i in incidents if start_teams[i.id]]
    shared = shares_a_responder([start_teams[i.id] for i in variables])

    best_obj: Objective = NO_PLAN
    best: tuple[list[Team], list[Incident], list[str]] = ([], [], [])
    nodes = 0
    hit_limit = False

    def search(
        unassigned: list[Incident], sts: dict[str, ResponderState],
        chosen: list[tuple[Incident, Team]], skipped: list[str],
        late_w: float, size: int, resp: float,
    ) -> None:
        """@brief Recursive backtracking over the unassigned incidents of one branch."""
        nonlocal best_obj, best, nodes, hit_limit
        if hit_limit:
            return
        if not unassigned:  # complete assignment: keep it if strictly better
            if (late_w, size, resp) < best_obj:
                best_obj = (late_w, size, resp)
                best = ([t for _, t in chosen], [i for i, _ in chosen], list(skipped))
            return

        # Forward checking: recompute every remaining incident's teams and ON-TIME teams in this
        # branch. An empty on-time set does NOT fail the branch (deadlines are soft); it only means
        # that incident is guaranteed late, so its weight is added to a lower bound.
        # Why the A1 bound is still valid with teams: assigning more jobs only makes a responder
        # free LATER and somewhere else. By the triangle inequality of shortest paths each member
        # then arrives no earlier; a later start can also fall outside its shift (option gone, D4)
        # or make it finish after its next shift start (team gone, D5), and a job never ends inside
        # a later shift (D5), so the base reset cannot make anyone earlier either. The team arrival
        # is the MAX over its members, so it cannot get earlier: on-time sets only shrink.
        # Team sizes and response times only grow, so (bound, size, resp) is a lexicographic lower
        # bound on every completion of this branch.
        teams = {i.id: planner.teams(i, sts) for i in unassigned}
        ontime = {i.id: [t for t in teams[i.id] if not t.late] for i in unassigned}
        bound = late_w + sum(WEIGHTS[i.priority] for i in unassigned if not ontime[i.id])
        if prune and (bound, size, resp) >= best_obj:  # branch and bound: cannot beat the best
            return

        # MRV: fewest on-time teams first (ties: higher weight, earlier deadline, id).
        inc = min(unassigned, key=lambda i: (len(ontime[i.id]), -WEIGHTS[i.priority],
                                             i.deadline, id_key(i.id)))
        rest = [i for i in unassigned if i is not inc]
        options = teams[inc.id]  # sorted: smaller team, earliest arrival, ids

        if not options:  # nobody can serve it from where they are in THIS branch: counts as missed
            search(rest, sts, chosen, skipped + [inc.id], late_w + WEIGHTS[inc.priority], size, resp)
            return
        for team in options:
            nodes += 1
            if nodes > node_limit:
                hit_limit = True
                return
            search(rest, _apply(sts, team, inc.location), chosen + [(inc, team)], skipped,
                   late_w + (WEIGHTS[inc.priority] if team.late else 0),
                   size + team.size, resp + (team.arrival - inc.timestamp))

    search(variables, states, [], [], 0.0, 0, 0.0)
    if best_obj == NO_PLAN:
        # The node limit was hit before even ONE complete plan was found (only possible when
        # node_limit < number of incidents): fall back to greedy so no incident silently vanishes.
        g_assign, g_unhandled, g_states, g_stats = greedy(scenario, costs, now, incidents, states,
                                                          routes)
        return g_assign, g_unhandled, g_states, AllocationStats(
            nodes, True, g_stats.late_weight, g_stats.response_time, g_stats.team_size, shared)
    teams_chosen, incs_chosen, skipped = best
    assignments = [a for inc, team in zip(incs_chosen, teams_chosen) for a in _assignments(inc, team)]
    stats = AllocationStats(nodes, hit_limit, best_obj[0], best_obj[2], best_obj[1], shared)
    return (assignments, sorted(unhandled + skipped, key=id_key),
            _final_states(states, assignments, incidents), stats)


def greedy(
    scenario: Scenario,
    costs: dict[Edge, EdgeCost],
    now: float,
    incidents: Sequence[Incident],
    states: dict[str, ResponderState],
    routes: RouteCache | None = None,
) -> AllocationResult:
    """@brief Baseline: incidents in id order, each gets the team with the earliest team arrival
    (ties: smaller team, then responder ids).
    @param scenario The scenario.
    @param costs Edge costs.
    @param now Time of the round (s).
    @param incidents The round's incidents.
    @param states Responder states at the start of the round.
    @param routes The simulation's RouteCache (D8); a new one is made if None.
    @return Same format as allocate (nodes = one decision per incident).
    """
    planner = _Planner(scenario, routes or RouteCache(scenario, costs), now)
    sts = dict(states)
    assignments: list[Assignment] = []
    unhandled: list[str] = []
    late_w = resp = 0.0
    size = 0
    shared = shares_a_responder([planner.teams(i, sts) for i in incidents])
    for inc in sorted(incidents, key=lambda i: id_key(i.id)):
        options = planner.teams(inc, sts)
        if not options:
            unhandled.append(inc.id)
            continue
        team = min(options, key=lambda t: (t.arrival, t.size,
                                           tuple(id_key(m.responder_id) for m in t.members)))
        assignments.extend(_assignments(inc, team))
        sts = _apply(sts, team, inc.location)
        late_w += WEIGHTS[inc.priority] if team.late else 0
        resp += team.arrival - inc.timestamp
        size += team.size
    # nodes = one decision per incident (greedy never backtracks)
    return assignments, unhandled, sts, AllocationStats(len(incidents), False, late_w, resp, size,
                                                      shared)
