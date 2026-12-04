"""Select the 30-profile label pool per brief (EVAL-01), seed 7, BEFORE any labelling or tuning.

Per brief: 12 from plain BM25 on the brief text (real candidates), 8 planted trap/adjacent profiles that touch the
brief's skills (from the manifest/silver, mechanically; the labeller never sees why a profile was chosen),
10 random from the rest. Output order is shuffled so the labeller cannot infer the stratum.

    python -m tools.select_label_pool
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from hiresense.corpus import Corpus

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    rng = random.Random(7)
    corpus = Corpus.load(ROOT / "data" / "profiles.json")
    briefs = json.loads((ROOT / "data" / "briefs.json").read_text(encoding="utf-8"))
    silver = json.loads((ROOT / "data" / "silver_truth.json").read_text(encoding="utf-8"))
    pools = {}
    for b in briefs:
        bid = b["id"]
        query = b["text"]
        if bid == "b2":  # vague: pool from the clarified need, as gold requirements are post-clarification
            query = "python aws backend pune startup cloud"
        top = [r["profile_id"] for r in corpus.index.search(query, limit=60)["results"]]
        pool = top[:12]
        planted = [pid for pid, v in silver.items()
                   if pid not in pool and (v["intended"].get(bid) or bid in v["adjacent_for"] or v["archetype"].startswith(bid + "_"))]
        rng.shuffle(planted)
        pool += planted[:8]
        rest = [pid for pid in corpus.ids if pid not in pool]
        rng.shuffle(rest)
        pool += rest[: 30 - len(pool)]
        rng.shuffle(pool)
        pools[bid] = pool
    out = ROOT / "eval" / "labels" / "label_pool.json"
    out.write_text(json.dumps(pools, indent=1) + "\n", encoding="utf-8", newline="\n")
    print({k: len(v) for k, v in pools.items()})


if __name__ == "__main__":
    main()
