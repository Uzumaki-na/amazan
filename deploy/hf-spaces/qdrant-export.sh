#!/usr/bin/env bash
# ───────────────────────────────────────────────────────────────
# qdrant-export — Export Qdrant collection for HF Spaces (Tier 1)
# ───────────────────────────────────────────────────────────────
# Creates a portable snapshot of the Qdrant collection that can be
# baked into the HF Spaces Docker image for embedded read-only mode.
#
# Usage:
#   ./deploy/hf-spaces/qdrant-export.sh [collection] [output-dir]
#
# Defaults:
#   collection: amazan-products
#   output-dir: ./deploy/hf-spaces/qdrant-snapshot/
#
# Prerequisites:
#   - Qdrant port-forward active: kubectl -n amazan-infra port-forward svc/qdrant 6333:6333
#   - curl and jq installed
# ───────────────────────────────────────────────────────────────

set -euo pipefail

COLLECTION="${1:-amazan-products}"
OUTDIR="${2:-$(dirname "$0")/qdrant-snapshot}"
QDRANT_URL="${QDRANT_URL:-http://localhost:6333}"

mkdir -p "$OUTDIR"

echo "==> Exporting collection: $COLLECTION"
echo "    Qdrant URL: $QDRANT_URL"
echo "    Output:     $OUTDIR"
echo ""

# 1. Check collection exists
if ! curl -sf "$QDRANT_URL/collections/$COLLECTION" > /dev/null 2>&1; then
  echo "ERROR: Collection '$COLLECTION' not found at $QDRANT_URL"
  echo "       Available collections:"
  curl -sf "$QDRANT_URL/collections" | python3 -m json.tool 2>/dev/null || true
  exit 1
fi

echo "  [1/3] Collection exists ✓"

# 2. Get collection info (vector count, config)
curl -sf "$QDRANT_URL/collections/$COLLECTION" \
  | python3 -m json.tool > "$OUTDIR/collection-info.json"
echo "  [2/3] Collection info saved → collection-info.json"

# 3. Take snapshot via Qdrant API
SNAPSHOT=$(curl -sf -X POST "$QDRANT_URL/collections/$COLLECTION/snapshots" \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['result']['name'])" 2>/dev/null || true)

if [ -n "$SNAPSHOT" ]; then
  echo "  [3/3] Snapshot created: $SNAPSHOT"
  # Download snapshot
  curl -sf "$QDRANT_URL/collections/$COLLECTION/snapshots/$SNAPSHOT" \
    -o "$OUTDIR/$SNAPSHOT"
  echo "  [3/3] Snapshot downloaded → $OUTDIR/$SNAPSHOT"
else
  echo "  [3/3] WARN: Snapshot API unavailable (Qdrant server or port-forward not running)"
  echo "         Exporting via full point dump instead..."
  python3 -c "
import requests, json, sys
from qdrant_client import QdrantClient

client = QdrantClient(url='$QDRANT_URL')
count = client.count('$COLLECTION').count
print(f'         Points: {count}')

# Scroll all points in batches
batch_size = 100
records = []
offset = None
while True:
    batch = client.scroll(
        collection_name='$COLLECTION',
        limit=batch_size,
        offset=offset,
        with_payload=True,
        with_vectors=True,
    )
    records.extend(batch[0])
    offset = batch[1]
    if offset is None:
        break
    print(f'         Scrolled {len(records)}/{count}...', end='\r')

print(f'         Exported {len(records)} points → $OUTDIR/points-export.json.gz')
import gzip
with gzip.open('$OUTDIR/points-export.json.gz', 'wt', encoding='utf-8') as f:
    json.dump([r.model_dump() for r in records], f)
"
fi

echo ""
echo "==> Export complete. Files in: $OUTDIR"
echo "    To use in Docker, COPY this directory into the image."
echo "    Then load via QdrantClient(location=':memory:', ...)."