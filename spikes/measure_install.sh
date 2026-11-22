#!/usr/bin/env bash
# Measure a judge's first run on this machine: install into a copy of the
# working tree with an empty uv cache, then the offline replay with the network
# cut (macOS: sandbox-exec denying outbound connections except to loopback and
# Unix sockets; Linux: unshare --net with only loopback up, sudo).
#
# Prints, path-free: the platform, the venv's Python (uv-managed or system; uv
# keeps managed interpreters outside the cache, so one already installed is
# neither downloaded nor counted), wall time of each install step, bytes received
# on the network interfaces during the install (every process on the machine
# counts, so it is an upper bound), the on-disk size of the uv cache, both
# venvs and the Relate binary, then the replay's wall time, its RESULT line and
# the peak summed RSS of the replay's whole process tree (sampled every 0.2 s).
#
#   spikes/measure_install.sh <empty-or-absent scratch dir>
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:?usage: spikes/measure_install.sh <scratch dir>}"
mkdir -p "$DEST"
[[ -z "$(ls -A "$DEST")" ]] || { echo "scratch dir must be empty" >&2; exit 2; }
DEST="$(cd "$DEST" && pwd)"
WORK="$DEST/repo"
export UV_CACHE_DIR="$DEST/uv-cache"

(cd "$REPO" && git ls-files -co --exclude-standard -z) |
  (cd "$REPO" && rsync -a --from0 --files-from=- ./ "$WORK/")

rx_bytes() {
  case "$(uname -s)" in
    Darwin) netstat -ibn | awk 'NR > 1 && $1 !~ /^lo/ && $3 ~ /^<Link/ {s += $7} END {print s + 0}' ;;
    Linux) awk 'NR > 2 {sub(/:/, " "); if ($1 != "lo") s += $2} END {print s + 0}' /proc/net/dev ;;
  esac
}
now() { python3 -c 'import time; print(f"{time.monotonic():.3f}")'; }
step() {
  local label="$1"; shift
  local t0 t1
  t0="$(now)"
  (cd "$WORK" && "$@") > "$DEST/$label.log" 2>&1
  t1="$(now)"
  printf '%-22s %6.1f s\n' "$label" "$(python3 -c "print($t1 - $t0)")"
}
kib() { du -sk "$1" | awk '{printf "%.1f MiB", $1 / 1024}'; }

echo "platform: $(uname -s) $(uname -m)"
echo "uv: $(uv --version)"
rx0="$(rx_bytes)"
step uv-sync uv sync --frozen
step uv-sync-toolgraph uv sync --frozen --project envs/toolgraph
step install-relate scripts/install-relate.sh
rx1="$(rx_bytes)"
python3 -c "print(f'received during install: {($rx1 - $rx0) / 2**20:.1f} MiB (all interfaces but loopback)')"
"$WORK/.venv/bin/python" -I -c 'import sys
from pathlib import Path
managed = Path(sys.argv[1]).resolve() in Path(sys.base_prefix).resolve().parents
print("python:", sys.version.split()[0], "(uv-managed)" if managed else "(system)")' \
  "$(cd "$WORK" && uv python dir)"
echo "uv cache: $(kib "$UV_CACHE_DIR")"
echo ".venv: $(kib "$WORK/.venv")"
echo "envs/toolgraph/.venv: $(kib "$WORK/envs/toolgraph/.venv")"
echo ".tools (Relate): $(kib "$WORK/.tools")"

case "$(uname -s)" in
  Darwin)
    # Outbound connections are denied except to loopback and Unix sockets (name
    # resolution goes through one). Measured 2026-11-19: this profile cannot
    # also cut inbound. With network-bind/network-inbound limited to
    # (local ip "localhost:*") a listener on 0.0.0.0 still binds and accepts a
    # connection to the LAN address, and (deny network*) plus loopback allows
    # let 1.1.1.1 through. The replay's servers listen on 127.0.0.1 only; full
    # isolation is the Linux path (unshare --net, as in CI).
    PROFILE='(version 1)(allow default)(deny network-outbound)(allow network-outbound (remote ip "localhost:*"))(allow network-outbound (remote unix-socket))'
    RUN=(sandbox-exec -p "$PROFILE" "$WORK/scripts/offline-replay" "$DEST/replay") ;;
  Linux)
    RUN=(sudo unshare --net -- sh -ec 'ip link set lo up
      exec setpriv --reuid="$1" --regid="$2" --clear-groups \
        env -i HOME="$3" PATH="$4" LANG=C.UTF-8 "$5" "$6"' \
      sh "$(id -u)" "$(id -g)" "$HOME" "$PATH" "$WORK/scripts/offline-replay" "$DEST/replay") ;;
esac

python3 - "$DEST/replay.log" "${RUN[@]}" <<'PY'
import subprocess, sys, time

log, cmd = sys.argv[1], sys.argv[2:]

def tree_rss(root: int) -> int:
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    rows = [tuple(int(x) for x in line.split()) for line in out.splitlines() if line.strip()]
    children: dict[int, list[int]] = {}
    rss = {}
    for pid, ppid, kb in rows:
        children.setdefault(ppid, []).append(pid)
        rss[pid] = kb
    total, todo = 0, [root]
    while todo:
        pid = todo.pop()
        total += rss.get(pid, 0)
        todo.extend(children.get(pid, []))
    return total

t0 = time.monotonic()
with open(log, "w") as f:
    proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    peak = 0
    while proc.poll() is None:
        peak = max(peak, tree_rss(proc.pid))
        time.sleep(0.2)
wall = time.monotonic() - t0
lines = open(log, encoding="utf-8", errors="replace").read().splitlines()
offline = [l for l in lines if l.startswith("[ok] offline") or l.startswith("[FAIL] offline")]
result = [l for l in lines if l.startswith("RESULT:")]
for l in offline:
    print(l)
print(f"offline replay: exit {proc.returncode}, {wall:.1f} s, {result[-1] if result else 'no RESULT line'}")
print(f"peak RSS of the replay's process tree: {peak / 1024:.0f} MiB")
sys.exit(proc.returncode)
PY
