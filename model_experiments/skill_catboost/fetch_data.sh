#!/usr/bin/env bash
# Fetch the skill_catboost data bundle (GitHub release skill-catboost-data-v1 on rrenaud/KQuity)
# into data/skill_catboost/ (or $KQ_SKILL_DATA) and verify checksums. Idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${KQ_SKILL_DATA:-$ROOT/data/skill_catboost}"
URL=https://github.com/rrenaud/KQuity/releases/download/skill-catboost-data-v1
mkdir -p "$DEST"
cd "$DEST"
cat > SHA256SUMS <<'SUMS'
864c4b82d0f8157d9d1c2add3b93039e3fe48c243a7ffba40030a4f84fc767ac  eval2026_casual.kqg
17e2baa77974c037464c5d3fe1bb2ddf1299b0e5953e0b8a1a412585eaddc23a  eval2026_competitive.kqg
c638d806a6720798c8b6e316bd54406a25394ad4ac474c8720270df381bc6d18  eval2026_late_tourn26_wide.kqg
89e9df12fbdcfceabee2183b616404045b9de9765ced3e61551fbe536cf1cd1f  eval2026_tourn.kqg
8bd34e5d65a3588948808ed2b0107966738200b91afa28949dd21a7c83c78c26  pregame_ratings.parquet
ab48c7da4bc72d847fd8e64c79afe1750596a7cf9d6e750e2613e3cd9720d952  train_pre2026.kqg
SUMS
while read -r sum f; do
  if [ -f "$f" ] && echo "$sum  $f" | sha256sum -c --quiet - 2>/dev/null; then continue; fi
  echo "fetching $f"
  curl -fsSL --retry 3 -o "$f.part" "$URL/$f" && mv "$f.part" "$f"
done < SHA256SUMS
sha256sum -c SHA256SUMS
