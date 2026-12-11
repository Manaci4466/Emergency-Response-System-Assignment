"""Phase 7 (A2) tests: paired comparison bookkeeping and the interrupted-move counter."""
from src.evaluate import COMPARISONS, POLICIES, summary_tables


def test_paired_counts_on_synthetic_rows() -> None:
    rows = []
    for d in range(3):
        for p, r in POLICIES:
            name = f"{p}+{r}"
            base = {"deadlines_met_pct": 50.0, "critical_on_time_pct": 20.0, "weighted_missed": 800}
            if name == "csp+mlp":  # better on 2 days, equal on 1
                base = {"deadlines_met_pct": 50.0 + (d > 0), "critical_on_time_pct": 20.0,
                        "weighted_missed": 800 - 10 * (d > 0)}
            rows.append({"day": f"S{d}", "policy": name, "avg_response_s": 1.0, "unhandled": 0,
                         "overtime_s": 0.0, "moves": 0, "move_time_s": 0.0, "moves_cut": 0, **base})
    lines = summary_tables(rows)
    mlp_vs_none = next(line for line in lines if line.startswith("| csp+mlp | csp+none |"))
    assert "+0.67; 2/1/0" in mlp_vs_none  # deadlines met: mean +2/3, better 2, equal 1, worse 0
    assert "-6.67; 2/1/0" in mlp_vs_none  # weighted missed: lower is better
    assert ("csp+mlp", "csp+tod") in COMPARISONS and ("csp+mlp", "csp+persistence") in COMPARISONS


def test_cut_moves_counter_matches_the_moves() -> None:
    from src.data_loader import load_city
    from src.districts import demand_map, waiting_nodes
    from src.forecasters import make_forecaster
    from src.incident_source import GENERATOR_DIR, GeneratorSource
    from src.reposition import Repositioner
    from src.simulator import simulate
    city = load_city(GENERATOR_DIR / "city")
    dm, waiting = demand_map(city), waiting_nodes(city)
    res = simulate(city, source=GeneratorSource(42, "training", 0),
                   reposition=Repositioner(city, make_forecaster("persistence", dm), dm, waiting))
    shortened = sum(1 for m in res.moves if m["path"][-1] not in waiting)
    assert 0 < shortened <= res.cut_moves  # cut moves that never left their first node are dropped
