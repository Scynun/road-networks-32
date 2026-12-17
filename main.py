"""Multi-source shortest paths for the make.fun road-networks bounty.

Reads T directed weighted maps, and for each map prints the number of
nodes reachable from any hub and the sum of their shortest distances.

Grading harness: the single input file is /input/<id>.in and the answer
goes to /output/<id>.out.  With no /input file (local sample check) the
program reads stdin and writes stdout instead.

Method, per map:
  * numbers are parsed in one streaming pass (map(int, data.split()));
  * roads are packed into one int each, (w << 13) | v, in adjacency
    lists -- except dense small maps (M > 2*N*N), where a min-weight
    matrix first collapses parallel roads.  Self-roads are kept: they
    can never relax a settled node, and skipping the u != v test in
    the per-road loop is measurably faster;
  * Dijkstra from all hubs at once.  When every road is short
    (max weight <= 255, which covers the zero-length maps) a circular
    Dial bucket queue replaces the heap, with a small heap of the
    distances whose bucket is non-empty so empty distance steps are
    jumped over instead of scanned; otherwise heap entries are packed
    ints, (distance << 13) | node, since N <= 5000 < 8192.  With that
    packing a relaxation is one addition: the candidate heap entry
    for road e out of a node settled at distance d is (d << 13) + e,
    whose low 13 bits are v and whose remaining bits are d + w
    (v < 8192, so the addition never carries into them).
  * The cyclic garbage collector is disabled: the program builds
    many short-lived lists and no reference cycles, so collection
    passes are pure overhead in a one-shot grading run.
"""

import gc
import sys
from itertools import islice
from posix import listdir
from _heapq import heapify, heappop, heappush

gc.disable()

INF = 1 << 62


def solve(data):
    it = map(int, data.split())
    nxt = it.__next__
    # Bind the heap primitives once: the relaxation loop below calls
    # them per settled node / improved edge, so avoid global lookups.
    pop = heappop
    push = heappush
    out = []
    for _ in range(nxt()):
        n = nxt()
        m = nxt()
        s = nxt()
        # list(islice(...)) consumes the hub tokens in C instead of a
        # Python-level list comprehension calling nxt() s times.
        hubs = list(islice(it, s))
        maxw = 0
        if m > 2 * n * n:
            # Dense map: keep only the shortest road of each parallel set.
            big = 1 << 30
            mat = [[big] * n for _ in range(n)]
            edges = islice(it, 3 * m)
            for u, v, w in zip(edges, edges, edges):
                row = mat[u]
                if w < row[v]:
                    row[v] = w
                    if w > maxw:
                        maxw = w
            adj = [[(w << 13) | v for v, w in enumerate(row) if w < big]
                   for row in mat]
        else:
            adj = [[] for _ in range(n)]
            if m:
                edges = islice(it, 3 * m)
                # Plain adj[u].append beat a pre-bound appends table
                # in paired benchmarks (building the table of bound
                # methods costs more than the attribute lookups).
                for u, v, w in zip(edges, edges, edges):
                    adj[u].append((w << 13) | v)
                    if w > maxw:
                        maxw = w
        dist = [INF] * n
        for h in hubs:
            dist[h] = 0
        count = 0
        total = 0
        if maxw <= 255:
            # Dial's algorithm: tentative distances always lie within
            # [cur, cur + maxw], so a circular bucket array of width
            # maxw + 1 suffices and each bucket holds one distance.
            # A small heap of distances with a non-empty bucket lets
            # cur jump over empty steps (a long chain of short roads
            # would otherwise scan every integer distance).
            width = maxw + 1
            buckets = [[] for _ in range(width)]
            # hubs is not needed after dist is seeded, so hand the
            # list itself to bucket 0 instead of copying it (the
            # bucket is cleared in place below).
            buckets[0] = hubs
            active = [0]
            while active:
                cur = pop(active)
                idx = cur % width
                bucket = buckets[idx]
                if not bucket:
                    continue
                for u in bucket:
                    if dist[u] != cur:
                        continue  # stale entry, already improved
                    dist[u] = -1  # settled; nothing can improve it
                    count += 1
                    total += cur
                    for e in adj[u]:
                        v = e & 8191
                        w = e >> 13
                        nd = cur + w
                        if nd < dist[v]:
                            dist[v] = nd
                            j = idx + w
                            if j >= width:
                                j -= width
                            b = buckets[j]
                            if not b:
                                push(active, nd)
                            b.append(v)
                bucket.clear()
                if count == n:
                    break
        else:
            heap = hubs  # packed entries: (distance << 13) | node;
            # hubs is dead after seeding dist, so reuse it as the heap
            if s > 1:
                heapify(heap)
            while heap:
                x = pop(heap)
                d = x >> 13
                u = x & 8191
                if d != dist[u]:
                    continue  # stale entry, already improved
                dist[u] = -1
                count += 1
                total += d
                if count == n:
                    break
                # Candidate entry = (d << 13) + e: low 13 bits are
                # the target node, the rest is the new distance.
                base = d << 13
                for e in adj[u]:
                    y = base + e
                    v = y & 8191
                    nd = y >> 13
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, y)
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
