"""@brief Phase 6b (A1) + Phase 3 (A2): performance statistics and the statistics.txt text.

Definitions (all times in seconds):
  - handled            = incidents with an assigned team (one or more responders)
  - responders used    = distinct responders with at least one assignment
  - response time      = TEAM arrival (last member) - incident timestamp, averaged over HANDLED
                         incidents only
  - deadlines met (%)  = on-time arrivals (arrival ≤ deadline) / ALL incidents; unhandled = missed
  - weighted missed    = Σ priority weight (Critical 8, High 4, Medium 2, Low 1) of late or unhandled

These are EXPECTED times under the model (Bayes road status + HMM traffic), not observed ground truth.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from src.allocation import WEIGHTS, Assignment, id_key
from src.data_loader import PRIORITIES, Incident, Shifts
from src.duty import shift_containing


@dataclass(frozen=True)
class PriorityStats:
    """@brief Counts for one priority level.

    @par Fields
    - total: incidents of this priority.
    - handled: of which assigned.
    - on_time: of which on time.
    """
    total: int
    handled: int
    on_time: int


@dataclass(frozen=True)
class Statistics:
    """@brief All statistics of one plan.

    @par Fields
    - total, handled, on_time: incident counts.
    - responders_used: distinct responders with at least one assignment.
    - avg_response_time: over handled incidents, None if nothing was handled.
    - deadlines_met_pct: on-time / ALL incidents, in percent.
    - per_priority: priority -> PriorityStats.
    - late: (incident id, seconds late) for each late incident.
    - unhandled: unhandled incident ids.
    - weighted_missed: Σ priority weight of late or unhandled incidents.
    """
    total: int
    handled: int
    responders_used: int
    avg_response_time: float | None  # None if nothing was handled
    on_time: int
    deadlines_met_pct: float
    per_priority: dict[str, PriorityStats]
    late: list[tuple[str, float]]  # (incident id, seconds late)
    unhandled: list[str]
    weighted_missed: int  # Σ priority weight of late OR unhandled incidents

    @property
    def critical_on_time(self) -> str:
        """@brief Critical incidents on time, as "on time/total".
        @return E.g. "1/2", or "0/0" if there are no Critical incidents.
        """
        c = self.per_priority.get("Critical")
        return f"{c.on_time}/{c.total}" if c else "0/0"


def compute_statistics(
    incidents: Sequence[Incident], assignments: Sequence[Assignment], unhandled: Sequence[str]
) -> Statistics:
    """@brief Compute the statistics of a plan.
    @param incidents All incidents of the scenario (the denominator of deadlines met).
    @param assignments The plan's assignments.
    @param unhandled Ids of unhandled incidents.
    @return The Statistics.
    @exception ValueError If a responder appears twice for one incident, or a team's members
               disagree on the team arrival (the incident would then be counted wrongly).
    """
    by_id = {i.id: i for i in incidents}
    arrival = _team_arrivals(assignments)
    response = [arrival[i] - by_id[i].timestamp for i in arrival]
    on_time = {i for i in arrival if arrival[i] <= by_id[i].deadline}
    late = sorted(((i, arrival[i] - by_id[i].deadline) for i in arrival if i not in on_time),
                  key=lambda x: id_key(x[0]))
    per_priority = {
        p: PriorityStats(
            total=sum(1 for i in incidents if i.priority == p),
            handled=sum(1 for i in arrival if by_id[i].priority == p),
            on_time=sum(1 for i in on_time if by_id[i].priority == p),
        )
        for p in PRIORITIES
        if any(i.priority == p for i in incidents)
    }
    total = len(incidents)
    return Statistics(
        total=total,
        handled=len(arrival),
        responders_used=len({a.responder_id for a in assignments}),
        avg_response_time=sum(response) / len(response) if response else None,
        on_time=len(on_time),
        deadlines_met_pct=100.0 * len(on_time) / total if total else 100.0,
        per_priority=per_priority,
        late=late,
        unhandled=sorted(unhandled, key=id_key),
        weighted_missed=sum(WEIGHTS[by_id[i].priority] for i, _ in late)
        + sum(WEIGHTS[by_id[i].priority] for i in unhandled),
    )


def _team_arrivals(assignments: Sequence[Assignment]) -> dict[str, float]:
    """@brief Incident id -> team arrival (all skills on scene), checking that each team is consistent.
    @param assignments The plan's assignments (one per team member).
    @return The team arrival per handled incident.
    @exception ValueError If a responder appears twice for one incident or members disagree.
    """
    arrival: dict[str, float] = {}
    members: set[tuple[str, str]] = set()
    for a in assignments:
        if (a.incident_id, a.responder_id) in members:
            raise ValueError(f"{a.responder_id} is assigned twice to {a.incident_id}")
        members.add((a.incident_id, a.responder_id))
        if arrival.setdefault(a.incident_id, a.team_arrival) != a.team_arrival:
            raise ValueError(f"members of the team for {a.incident_id} disagree on its arrival")
    return arrival


@dataclass(frozen=True)
class DayStatistics:
    """@brief Assignment 2 statistics of one simulated day (added after the A1 statistics).

    @par Fields
    - by_skills: number of required skills -> (on time, total), e.g. {1: (200, 239), 2: (120, 181)}.
    - unhandled_end: incidents still pending at the end of the day.
    - overtime: Σ over team members of (finish - end of the shift the job started in), if positive (s).
    - team_sizes: team size -> number of handled incidents.
    - moves, move_time: repositioning moves and their total duration (s).
    - rounds, rounds_multi, rounds_shared: allocation rounds, rounds with >= 2 incidents, and rounds
      where two incidents had a responder in common in their teams (where the CSP's MRV job order
      can matter).
    """
    by_skills: dict[int, tuple[int, int]]
    unhandled_end: int
    overtime: float
    team_sizes: dict[int, int]
    moves: int
    move_time: float
    rounds: int
    rounds_multi: int
    rounds_shared: int


def compute_day_statistics(
    incidents: Sequence[Incident], assignments: Sequence[Assignment], unhandled: Sequence[str],
    shifts: Shifts, rounds: Sequence = (), moves: Sequence = (),
) -> DayStatistics:
    """@brief The Assignment 2 statistics of one day.
    @param incidents All released incidents of the day.
    @param assignments The plan's assignments (one per team member).
    @param unhandled Incidents still pending at the end of the day.
    @param shifts Responder shifts (for overtime).
    @param rounds RoundStats of the simulation (fields incident_ids and shared_responder are used).
    @param moves Repositioning moves (objects with start and arrival; empty until Phase 6).
    @return The DayStatistics.
    """
    arrival = _team_arrivals(assignments)
    by_skills: dict[int, tuple[int, int]] = {}
    for k in sorted({len(i.required_skills) for i in incidents}):
        group = [i for i in incidents if len(i.required_skills) == k]
        on_time = sum(1 for i in group if i.id in arrival and arrival[i.id] <= i.deadline)
        by_skills[k] = (on_time, len(group))
    overtime = 0.0
    for a in assignments:  # only the last job of a shift can run past its end (D4)
        shift = shift_containing(shifts, a.responder_id, a.start)
        if shift is not None:
            overtime += max(0.0, a.finish - shift[1])
    team_sizes = Counter(Counter(a.incident_id for a in assignments).values())
    return DayStatistics(
        by_skills=by_skills,
        unhandled_end=len(unhandled),
        overtime=overtime,
        team_sizes=dict(sorted(team_sizes.items())),
        moves=len(moves),
        move_time=sum(m.arrival - m.start for m in moves),
        rounds=len(rounds),
        rounds_multi=sum(1 for r in rounds if len(r.incident_ids) >= 2),
        rounds_shared=sum(1 for r in rounds if r.shared_responder),
    )


def format_day_statistics(day: DayStatistics) -> list[str]:
    """@brief The Assignment 2 block of statistics.txt.
    @param day The DayStatistics.
    @return Its lines (inserted before the Definitions block).
    """
    lines = ["", "Assignment 2 details:"]
    for k, (on_time, total) in day.by_skills.items():
        pct = 100.0 * on_time / total if total else 100.0
        lines.append(f" * Deadlines met, {k}-skill incidents: {on_time} / {total} ({pct:.1f}%)")
    sizes = ", ".join(f"{n} x size {s}" for s, n in day.team_sizes.items()) or "none"
    lines += [
        f" * Unhandled at end of day: {day.unhandled_end}",
        f" * Overtime (work after shift end): {day.overtime:.1f} s",
        f" * Team sizes: {sizes}",
        f" * Moves: {day.moves} (total move time {day.move_time:.1f} s)",
        f" * Allocation rounds: {day.rounds}; with >= 2 incidents: {day.rounds_multi}; "
        f"with a shared responder: {day.rounds_shared}",
    ]
    return lines


DAY_DEFINITIONS = [
    " * Team arrival: arrival of the LAST team member (all required skills on scene).",
    " * Overtime: per team member, finish minus the end of the shift in which the job started, if > 0.",
    " * Shared responder: two incidents of one round had a responder in common in their candidate"
    " teams; only then can the CSP's fixed (MRV) job order miss a better plan.",
]


def format_statistics(stats: Statistics, header: str = "", notes: Sequence[str] = (),
                      day: DayStatistics | None = None) -> str:
    """@brief The text of statistics.txt.

    Starts with the four required lines in the assignment's format, then details and a Definitions
    block.
    @param stats The statistics.
    @param header Settings shown after "Details" (policy, tau, ...).
    @param notes Extra detail lines from the run (heuristic used, node-limit warnings).
    @param day Assignment 2 statistics; None (A1 scenarios) leaves the A1 text unchanged.
    @return The complete text.
    """
    avg = "n/a" if stats.avg_response_time is None else f"{stats.avg_response_time:.1f} s"
    lines = [
        "System statistics:",
        "",
        f" * {stats.handled} incidents handled",
        f" * {stats.responders_used} responders used",
        f" * Average response time: {avg}",
        f" * Deadlines met: {stats.deadlines_met_pct:.1f}%",
        "",
        "Details" + (f" ({header})" if header else "") + ":",
        f" * Incidents in scenario: {stats.total} (handled {stats.handled}, "
        f"unhandled {len(stats.unhandled)})",
        f" * On time: {stats.on_time} / {stats.total}",
        f" * Critical on time: {stats.critical_on_time}",
        f" * Priority-weighted missed (late or unhandled): {stats.weighted_missed}",
        " * Per priority (total / handled / on time):",
    ]
    for p, ps in stats.per_priority.items():
        pct = 100.0 * ps.on_time / ps.total
        lines.append(f"     {p:<8} {ps.total} / {ps.handled} / {ps.on_time}  ({pct:.1f}% on time)")
    late = ", ".join(f"{i} (+{d:.1f} s)" for i, d in stats.late) or "none"
    lines += [
        f" * Late incidents: {late}",
        f" * Unhandled incidents: {', '.join(stats.unhandled) or 'none'}",
        *(f" * {note}" for note in notes),
        *(format_day_statistics(day) if day is not None else []),
        "",
        "Definitions:",
        " * Units: seconds (s). Times are absolute simulation times from t = 0.",
        " * Incidents handled: incidents with an assigned responder.",
        " * Responders used: distinct responders with at least one assignment.",
        " * Average response time: mean of (arrival - incident timestamp) over handled incidents only.",
        " * Deadlines met: on-time arrivals (arrival <= deadline) / ALL incidents;"
        " unhandled incidents count as missed.",
        " * Priority-weighted missed: sum of priority weights (Critical 8, High 4, Medium 2, Low 1)"
        " of late or unhandled incidents.",
        " * All times are EXPECTED times under the model (Bayesian road status + HMM traffic),"
        " not observed ground truth.",
        *(DAY_DEFINITIONS if day is not None else []),
    ]
    return "\n".join(lines) + "\n"
