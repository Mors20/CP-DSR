"""Check feature-cache membership and sampling multiplicity against a manifest."""
import argparse
import json
from collections import Counter
from pathlib import Path
from release_paths import resolve_records

def members(paths, anchor):
    result = Counter()
    for path in paths:
        with path.open() as stream:
            for n, line in enumerate(stream, 1):
                r = json.loads(line)
                if not r.get("src") or r.get("error"):
                    raise ValueError(f"{path}:{n}: invalid feature identity")
                result[resolve_records(r["src"], anchor=anchor)] += 1
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("caches", nargs="+", type=Path)
    a = p.parse_args()
    expected = members([a.manifest], a.manifest)
    actual = members(a.caches, a.manifest)
    if not expected or expected != actual:
        raise SystemExit(f"Feature membership mismatch: missing={sum((expected-actual).values())}, extra={sum((actual-expected).values())}")
