"""Probe: can a judge inspect the store a replay leaves, and can it be committed?

Runs two replays into fresh work directories, then measures, with the pinned
Relate CLI and no server running:

1. whether the store opens directly (``query --read-only``), with no password
   and without ``RELATE_PREVIEW``; ``info`` counts and size;
2. the size of a single-file bundle (``clone`` to ``.rl``) and of a JSON
   snapshot (``clone --to-snapshot-format json``);
3. local paths in each form, by scanning raw bytes with positive controls
   (strings the graph does hold): a scan that misses them proves nothing;
4. which values differ between the two replays' graphs;
5. whether older values survive: the size of each replay store's WAL once its
   servers stop, and a value created, deleted and then cloned (the two live
   values next to it are the positive controls; these short strings stay
   readable in the parquet files).

Whether the committed file's graph can hold a run's password, approval key or paths is
not measured here: demo/snapshot.py explains why the replay test's comparison
(tests/test_replay_e2e.py) and the fixed placeholders cover that.

    .venv/bin/python -I spikes/probe_store_inspect.py > spikes/results/store-inspect.txt

Output names no local path: work directories print as ``<run1>``/``<run2>``.
"""

from __future__ import annotations

import getpass
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from demo.snapshot import graph_dump, query  # noqa: E402
from preflight.paths import RELATE_BIN, REPO, os_env  # noqa: E402

PRESENT = ("cleanup-agent", "Backups are never deleted", "demo://resource/data-protected")


def relate(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(RELATE_BIN), *args], capture_output=True, text=True, env=os_env(), check=False
    )


def size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def scan(path: Path, needles: list[str]) -> dict[str, int]:
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    blob = b"".join(p.read_bytes() for p in files)
    return {n: blob.count(n.encode()) for n in needles}


def main() -> int:
    user = getpass.getuser()
    absent = [str(REPO), str(Path.home()), "/Users/", "/home/", "/private/", user]
    with tempfile.TemporaryDirectory(prefix="store-inspect-") as tmp:
        tmp = Path(tmp)
        absent.append(str(tmp))
        runs = []
        for name in ("run1", "run2"):
            out = subprocess.run(
                [str(REPO / "scripts" / "replay"), "--workdir", str(tmp / name)],
                capture_output=True,
                text=True,
                check=False,
            )
            ok = out.returncode == 0 and "RESULT: PASS" in out.stdout
            print(f"[{'ok' if ok else 'FAIL'}] replay into <{name}>: exit {out.returncode}")
            if not ok:
                return 1
            runs.append(tmp / name / "store")
        store = runs[0]

        print("\n1. direct open, no server, no password, no RELATE_PREVIEW")
        labels = query(store, "MATCH (n) UNWIND labels(n) AS l RETURN l, count(*) AS c ORDER BY l")
        print("   labels:", json.dumps(labels, ensure_ascii=False))
        info = json.loads(relate("info", "--database", str(store), "--json").stdout)
        keys = ("layout", "codec", "node_count", "rel_count", "total_bytes", "wal_segments")
        print("   info:", json.dumps({k: info[k] for k in keys}))

        print("\n2. sizes")
        bundle, export = tmp / "store.rl", tmp / "export"
        assert relate("clone", str(store), str(bundle)).returncode == 0
        assert (
            relate("clone", "--to-snapshot-format", "json", str(store), str(export)).returncode == 0
        )
        for label, path in (("directory store", store), (".rl bundle", bundle), ("json", export)):
            print(f"   {label}: {size(path)} bytes")

        print("\n3. raw-byte scan: positive controls, then local paths")
        for label, path in (("directory store", store), (".rl bundle", bundle), ("json", export)):
            hits = scan(path, list(PRESENT))
            found = sum(1 for v in hits.values() if v)
            local = scan(path, absent)
            verdict = "readable" if found == len(PRESENT) else "compressed: a miss proves nothing"
            print(
                f"   {label}: controls {found}/{len(PRESENT)} ({verdict}); "
                f"local-path hits {sum(local.values())}"
            )

        print("\n4. values that differ between the two replays (graph read by Cypher)")
        a, b = (query(s, "MATCH (n) RETURN labels(n) AS l, properties(n) AS p") for s in runs)

        def ident(row):
            p = row["p"]
            key = next((p[k] for k in ("key", "uri", "id", "name") if k in p), "?")
            return f"{row['l'][0]}:{key}"

        a = {ident(r): r["p"] for r in a}
        b = {ident(r): r["p"] for r in b}
        print(f"   same node identities: {sorted(a) == sorted(b)} ({len(a)})")
        for k in sorted(a):
            for f in sorted(set(a[k]) | set(b.get(k, {}))):
                if a[k].get(f) != b.get(k, {}).get(f):
                    print(f"   differs: {k}.{f}")
        same = graph_dump(runs[0]) == graph_dump(runs[1])
        print(f"   graph_dump (those masked, every other node/relationship property): equal={same}")

        print("\n5. older values: the replay store's WAL, and a deleted value in a clone")
        for name, s in zip(("run1", "run2"), runs, strict=True):
            logs = sorted((s / "wal").glob("*.log"))
            print(
                f"   <{name}> WAL after the servers stop: {[p.stat().st_size for p in logs]} bytes"
            )
        src = tmp / "markers"
        for statement in (
            "CREATE (:Keep {v: 'KEEP-live-0001'}), (:Gone {v: 'GONE-deleted-0002'})",
            "MATCH (g:Gone) DELETE g",
            "MATCH (k:Keep) SET k.w = 'KEEP-second-0003'",
        ):
            assert relate("query", "--database", str(src), statement).returncode == 0
        assert relate("clone", str(src), str(tmp / "markers.rl")).returncode == 0
        assert relate("clone", str(tmp / "markers.rl"), str(tmp / "markers-back")).returncode == 0
        for label in ("markers", "markers.rl", "markers-back"):
            hits = scan(tmp / label, ["KEEP-live-0001", "KEEP-second-0003", "GONE-deleted-0002"])
            print(f"   {label}: {hits}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
