"""Multi-source shortest paths for the make.fun road-networks bounty.

Reads T directed weighted maps, and for each map prints the number of
nodes reachable from any hub and the sum of their shortest distances.

Grading harness: the single input file is /input/<id>.in and the answer
goes to /output/<id>.out.  With no /input file (local sample check) the
program reads stdin and writes stdout instead.

Method, per map:
  * numbers are parsed in one streaming pass (map(int, data.split())),
    so no token list is materialised;
  * roads are packed into one int each, (v << 20) | w, in adjacency
    lists -- except dense small maps (M > 2*N*N), where a min-weight
    matrix first collapses parallel roads;
  * Dijkstra from all hubs at once.  When every road is short
    (max weight <= 16, which covers the zero-length maps) a circular
    Dial bucket queue replaces the heap; otherwise heap entries are
    packed ints, (distance << 13) | node, since N <= 5000 < 8192.
"""

import sys
from itertools import islice
from posix import listdir

try:
    from _heapq import heapify, heappop, heappush
except ImportError:  # pragma: no cover - _heapq is a CPython builtin
    from heapq import heapify, heappop, heappush

INF = 1 << 62
WMASK = (1 << 20) - 1  # weights are <= 10^6 < 2^20


def solve(data):
    it = map(int, data.split())
    nxt = it.__next__
    out = []
    for _ in range(nxt()):
        n = nxt()
        m = nxt()
        s = nxt()
        hubs = [nxt() for _ in range(s)]
        maxw = 0
        if m > 2 * n * n:
            # Dense map: keep only the shortest road of each parallel set.
            big = 1 << 30
            mat = [[big] * n for _ in range(n)]
            edges = islice(it, 3 * m)
            for u, v, w in zip(edges, edges, edges):
                if u != v:
                    row = mat[u]
                    if w < row[v]:
                        row[v] = w
                        if w > maxw:
                            maxw = w
            adj = [[(v << 20) | w for v, w in enumerate(row) if w < big]
                   for row in mat]
        else:
            adj = [[] for _ in range(n)]
            if m:
                edges = islice(it, 3 * m)
                for u, v, w in zip(edges, edges, edges):
                    if u != v:
                        adj[u].append((v << 20) | w)
                        if w > maxw:
                            maxw = w
        dist = [INF] * n
        for h in hubs:
            dist[h] = 0
        count = 0
        total = 0
        if maxw <= 16:
            # Dial's algorithm: tentative distances always lie within
            # [cur, cur + maxw], so a circular bucket array suffices.
            width = maxw + 1
            buckets = [[] for _ in range(width)]
            buckets[0] = list(hubs)
            bapp = [b.append for b in buckets]
            pending = s
            cur = 0
            idx = 0
            while pending:
                bucket = buckets[idx]
                if bucket:
                    for u in bucket:
                        pending -= 1
                        if dist[u] != cur:
                            continue  # stale entry, already improved
                        dist[u] = -1  # settled; nothing can improve it
                        count += 1
                        total += cur
                        for e in adj[u]:
                            v = e >> 20
                            w = e & WMASK
                            nd = cur + w
                            if nd < dist[v]:
                                dist[v] = nd
                                j = idx + w
                                if j >= width:
                                    j -= width
                                bapp[j](v)
                                pending += 1
                    bucket.clear()
                    if count == n:
                        break
                cur += 1
                idx += 1
                if idx == width:
                    idx = 0
        else:
            heap = list(hubs)  # packed entries: (distance << 13) | node
            heapify(heap)
            while heap:
                x = heappop(heap)
                d = x >> 13
                u = x & 8191
                if d != dist[u]:
                    continue  # stale entry, already improved
                dist[u] = -1
                count += 1
                total += d
                if count == n:
                    break
                for e in adj[u]:
                    v = e >> 20
                    nd = d + (e & WMASK)
                    if nd < dist[v]:
                        dist[v] = nd
                        heappush(heap, (nd << 13) | v)
        out.append("%d %d" % (count, total))
    return "\n".join(out) + "\n"


def main():
    try:
        names = [name for name in listdir("/input") if name.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
        with open("/output/" + name[:-3] + ".out", "wb") as f:
            f.write(solve(data).encode())
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
