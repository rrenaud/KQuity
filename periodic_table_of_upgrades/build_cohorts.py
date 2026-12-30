r"""Compute worker-state stats for the Say Yes to the Jess cohorts on all maps.

Run from the repo root:
    python -m periodic_table_of_upgrades.build_cohorts --data quality_filtered/encoded/all_games.kqg \
        --ratings player_ratings/pregame_ratings_prod_all.parquet --out-dir /tmp/formation-stats
    python -m periodic_table_of_upgrades.build_data /tmp/formation-stats/qf.json \
        --tournament /tmp/formation-stats/tournament.json \
        --late-tournament /tmp/formation-stats/late_tournament.json
"""

import argparse
from pathlib import Path
import subprocess
import sys

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Quality-filtered packed games")
    parser.add_argument("--ratings", required=True, help="Production pregame ratings parquet")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-workers", type=int, default=8)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    roles = [f"{team}_{role}" for team in ("blue", "gold")
             for role in ("queen", "drone1", "drone2", "drone3", "drone4")]
    rating_columns = [f"{role}_{field}" for role in roles for field in ("mu", "sigma")]
    ratings = pd.read_parquet(args.ratings, columns=["game_id", "source", *rating_columns])
    tournament = ratings[ratings["source"] == "tournament"]
    lower_ratings = sum(tournament[f"{role}_mu"] - 3 * tournament[f"{role}_sigma"] for role in roles)
    late = tournament[lower_ratings / len(roles) >= -0.35]

    # The worker-state analysis intersects these IDs with the packed QF games.
    for name, ids in (("tournament", tournament["game_id"]), ("late_tournament", late["game_id"])):
        (args.out_dir / f"{name}_ids.txt").write_text("".join(f"{game_id}\n" for game_id in ids))

    for name in ("tournament", "late_tournament", "qf"):
        command = [
            sys.executable, "-m", "worker_state_values", "--data", args.data,
            "--n-workers", str(args.n_workers), "--json", str(args.out_dir / f"{name}.json"),
        ]
        if name != "qf":
            command.extend(["--game-ids", str(args.out_dir / f"{name}_ids.txt")])
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
