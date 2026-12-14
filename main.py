"""Exact minimum vertex cover sizes for a batch of small graphs.

Reads the single ``<id>.in`` file in the input directory and writes one
integer per graph to ``<id>.out`` in the output directory.  The input
directory is ``$MAKEFUN_INPUT_DIR`` (default ``/input``) and the output
directory is ``$MAKEFUN_OUTPUT_DIR`` (default ``/output``).

Method
------
The minimum vertex cover size of a graph equals ``n - alpha`` where
``alpha`` is the size of a maximum independent set, so the solver finds
``alpha`` exactly with bitmask branch and bound:

1. Kernel reductions: isolated vertices belong to every maximum
   independent set, and for a leaf ``v`` with sole neighbour ``u`` some
   maximum independent set contains ``v`` (swap ``u`` for ``v`` if
   needed), so ``v`` can be taken and both ``v`` and ``u`` removed.
   Repeating this peels trees and forests away completely.
2. The remaining graph is split into connected components, which are
   solved independently and summed (this keeps disjoint unions of
   small hard pieces trivial).
3. Each component is solved as a maximum clique problem on the
   complement graph with a Tomita-style search: candidates are
   greedily coloured (a colour class of the complement is a clique of
   the original graph, so the number of colours bounds how many more
   independent vertices a branch can add) and branches whose colour
   bound cannot beat the incumbent are pruned.  Greedy independent
   sets (index order, degree order and dynamic min-degree) seed the
   incumbent, and small components are memoised across the batch by
   their exact renumbered adjacency, since batches repeat them.

Adjacency is stored as Python integer bitmasks (at most 40 vertices),
so neighbourhood intersections are single big-int operations.
Duplicate edge lines collapse naturally in the masks.
"""

import os

_BIT = [1 << i for i in range(40)]
_NUM = [str(i).encode() for i in range(41)]


def _peel(n, adj):
    """Apply isolated/leaf reductions.

    Returns ``(remaining_mask, taken)`` where ``taken`` vertices are
    guaranteed to be part of some maximum independent set.
    """
    deg = [adj[v].bit_count() for v in range(n)]
    stack = [v for v in range(n) if deg[v] <= 1]
    removed = 0
    taken = 0
    while stack:
        v = stack.pop()
        bit = _BIT[v]
        if removed & bit or deg[v] > 1:
            continue
        if deg[v] == 0:
            taken += 1
            removed |= bit
            continue
        # Leaf: take v, drop v and its sole remaining neighbour u.
        u = (adj[v] & ~removed).bit_length() - 1
        taken += 1
        removed |= bit | _BIT[u]
        for x in (v, u):
            q = adj[x] & ~removed
            while q:
                lsb = q & -q
                w = lsb.bit_length() - 1
                q ^= lsb
                deg[w] -= 1
                if deg[w] <= 1:
                    stack.append(w)
    return ((1 << n) - 1) & ~removed, taken


def _components(mask, adj):
    """Split ``mask`` into connected components (as masks)."""
    comps = []
    rest = mask
    while rest:
        lsb = rest & -rest
        rest &= ~lsb
        comp = lsb
        stack = [lsb.bit_length() - 1]
        while stack:
            nb = adj[stack.pop()] & rest
            while nb:
                b = nb & -nb
                nb ^= b
                rest &= ~b
                comp |= b
                stack.append(b.bit_length() - 1)
        comps.append(comp)
    return comps


def _alpha(comp, adj, cadj):
    """Maximum independent set size inside one component.

    Tomita-style maximum clique search on the complement graph:
    ``cadj[v]`` is v's neighbourhood in the complement, so a clique
    there is an independent set here.  Candidates are coloured
    greedily in the complement; each colour class is a clique of the
    original graph and therefore contributes at most one vertex to an
    independent set, which gives the pruning bound.
    """
    # Greedy independent sets as the initial incumbent.  Vertex labels
    # are arbitrary, so index order alone can seed a weak bound and
    # leave the search to close the gap; for larger components also
    # try a static increasing-degree order and a dynamic min-degree
    # greedy (repeatedly take a vertex of fewest remaining neighbours,
    # which is the classic strong heuristic for independent sets).
    # A tighter incumbent prunes every branch whose colour bound can
    # only match it, so this pays for itself on hard components.
    best = [0]
    blocked = 0
    q = comp
    while q:
        lsb = q & -q
        v = lsb.bit_length() - 1
        q ^= lsb
        if not blocked & lsb:
            best[0] += 1
            blocked |= adj[v] | lsb
    if comp.bit_count() >= 12:
        verts = []
        q = comp
        while q:
            lsb = q & -q
            verts.append(lsb.bit_length() - 1)
            q ^= lsb
        verts.sort(key=lambda v: (adj[v] & comp).bit_count())
        for order in (verts, verts[::-1]):
            got = 0
            blocked = 0
            for v in order:
                if not blocked & _BIT[v]:
                    got += 1
                    blocked |= adj[v] | _BIT[v]
            if got > best[0]:
                best[0] = got
        # Dynamic min-degree greedy.
        got = 0
        rest = comp
        while rest:
            pick = -1
            pick_deg = 41
            q = rest
            while q:
                lsb = q & -q
                v = lsb.bit_length() - 1
                q ^= lsb
                deg = (adj[v] & rest).bit_count()
                if deg < pick_deg:
                    pick_deg = deg
                    pick = v
                    if deg == 0:
                        break
            got += 1
            rest &= ~(adj[pick] | _BIT[pick])
        if got > best[0]:
            best[0] = got

    def expand(cand, cur, adj=adj, cadj=cadj, best=best):
        # Greedy colouring of cand in the complement graph.  Vertices
        # are packed as (colour << 6) | vertex, colours non-decreasing,
        # so popping from the end visits the largest colour first.
        verts = []
        append = verts.append
        colour = 0
        p = cand
        while p:
            colour += 1
            base = colour << 6
            avail = p
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                append(base | v)
                p &= ~lsb
                # Same colour class: must neighbour v in the original
                # graph (non-neighbour in the complement).
                avail &= adj[v]
        pop = verts.pop
        while verts:
            code = pop()
            if cur + (code >> 6) <= best[0]:
                return
            v = code & 63
            new_cand = cand & cadj[v]
            if new_cand:
                expand(new_cand, cur + 1)
            elif cur + 1 > best[0]:
                best[0] = cur + 1
            cand &= ~_BIT[v]

    expand(comp, 0)
    return best[0]


_ALPHA_CACHE = {}


def _comp_key(comp, adj):
    """Exact encoding of a component: its adjacency masks with the
    vertices renumbered 0..k-1 in bit order.  Two components with the
    same key are the same labelled graph, so a cached alpha is exact;
    a permuted copy simply misses the cache, never hits wrongly."""
    verts = []
    q = comp
    while q:
        lsb = q & -q
        verts.append(lsb.bit_length() - 1)
        q ^= lsb
    pos = {v: i for i, v in enumerate(verts)}
    key = []
    for v in verts:
        mask = 0
        q = adj[v] & comp
        while q:
            lsb = q & -q
            mask |= _BIT[pos[lsb.bit_length() - 1]]
            q ^= lsb
        key.append(mask)
    return tuple(key)


def solve_one(n, adj):
    """Exact minimum vertex cover size of one graph."""
    rest, taken = _peel(n, adj)
    if not rest:
        return n - taken
    full = (1 << n) - 1
    cadj = [full & ~adj[v] & ~_BIT[v] for v in range(n)]
    alpha = taken
    for comp in _components(rest, adj):
        # Batches repeat small components (triangles, odd cycles,
        # cliques) across graphs; cache those, where encoding is
        # cheaper than searching.  Large components are almost
        # always unique, so they skip the encoding cost entirely.
        if comp.bit_count() <= 24:
            key = _comp_key(comp, adj)
            got = _ALPHA_CACHE.get(key)
            if got is None:
                got = _alpha(comp, adj, cadj)
                _ALPHA_CACHE[key] = got
            alpha += got
        else:
            alpha += _alpha(comp, adj, cadj)
    return n - alpha


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(in_dir + "/" + name, "rb") as fh:
        nums = list(map(int, fh.read().split()))
    bit = _BIT
    answers = []
    i = 1
    for _ in range(nums[0]):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        seg = nums[i:i + 2 * m]
        i += 2 * m
        for u, v in zip(seg[0::2], seg[1::2]):
            adj[u] |= bit[v]
            adj[v] |= bit[u]
        answers.append(solve_one(n, adj))
    with open(out_dir + "/" + name[:-3] + ".out", "wb") as fh:
        fh.write(b"\n".join(map(_NUM.__getitem__, answers)) + b"\n")


if __name__ == "__main__":
    main()
