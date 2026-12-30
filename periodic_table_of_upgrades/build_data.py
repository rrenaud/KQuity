"""Build the chart data from worker-state stats.

Run from the repo root with:
    python -m periodic_table_of_upgrades.build_data worker_state_values.json
"""

import argparse
import json
from pathlib import Path
import re

from worker_state_values.team_state_value import (
    assign_characters,
    compute_transitions,
    load_worker_stats_json,
)

WORKER_STATE_PAGE = (
    Path(__file__).resolve().parents[1] / "worker_state_values" / "worker_state_values.html"
)


def load_team_sprites():
    """Reuse the sprite data embedded in the checked-in Worker State Values page."""
    with WORKER_STATE_PAGE.open(encoding="utf-8") as page:
        for line in page:
            match = re.fullmatch(r"const SPRITES = (\{.*\});\s*", line)
            if match:
                return json.loads(match[1])
    raise ValueError(f"Missing embedded worker sprites in {WORKER_STATE_PAGE}")


def load_cohort(path):
    states, counts, probabilities, extra = load_worker_stats_json(path)
    with open(path) as source:
        metadata = json.load(source).get("metadata", {})

    modes = extra.get("weighting_modes") or {
        "naive": {
            "win_prob": probabilities.tolist(),
            "win_ns": counts.tolist(),
            "win_prob_per_map": extra.get("win_prob_per_map", {}),
            "win_ns_per_map": extra.get("counts_per_map", {}),
        }
    }
    samples = {}
    for mode, stats in modes.items():
        by_map = {"overall": list(zip(stats["win_prob"], stats["win_ns"], strict=True))}
        for map_name, win_rates in stats["win_prob_per_map"].items():
            by_map[map_name] = list(zip(win_rates, stats["win_ns_per_map"][map_name], strict=True))
        samples[mode] = by_map
    return states, probabilities, {"games": metadata.get("n_games"), "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stats", help="Quality-filtered worker-state stats JSON")
    parser.add_argument("--tournament", help="Tournament worker-state stats JSON")
    parser.add_argument("--late-tournament", help="Late Tournament worker-state stats JSON")
    args = parser.parse_args()
    states, probabilities, qf = load_cohort(args.stats)
    cohorts = {"qf": qf}
    for name, path in (("tournament", args.tournament), ("late_tournament", args.late_tournament)):
        if path is None:
            continue
        cohort_states, _, cohort = load_cohort(path)
        if cohort_states != states:
            raise ValueError(f"Formation order in {path} differs from {args.stats}")
        cohorts[name] = cohort

    # Several interchangeable workers can produce the same formation pair.
    state_index = {state: index for index, state in enumerate(states)}
    transitions = compute_transitions(states, probabilities, state_index)
    edges = {"upgrades": set(), "deaths": set()}
    for transition in transitions:
        for action in transition["actions"]:
            group = "deaths" if action["type"] == "death" else "upgrades"
            edges[group].add((transition["src"], action["target"]))
    data = {
        "cohorts": cohorts,
        "formations": [list(state) for state in states],
        "lineups": [assign_characters(state) for state in states],
        "sprites": load_team_sprites(),
        **{group: sorted(pairs) for group, pairs in edges.items()},
    }
    path = Path(__file__).with_name("formation_data.js")
    path.write_text("const FORMATION_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")


if __name__ == "__main__":
    main()
