# Minimum Vertex Cover: Fast Exact Graph Kernel

Exact minimum vertex cover sizes for batches of up to 64 undirected
graphs of up to 40 vertices, in pure Python 3.13 (standard library only).

`main.py` reads the single `<id>.in` file from `$MAKEFUN_INPUT_DIR`
(default `/input`) and writes one integer per graph to `<id>.out` in
`$MAKEFUN_OUTPUT_DIR` (default `/output`).

Approach: minimum vertex cover = `n - alpha` (maximum independent set).
Isolated vertices and leaves are peeled off as kernel reductions, the
rest is split into connected components, and each component is solved
with a Tomita-style branch and bound (maximum clique on the complement
graph, greedy colouring bound) over integer bitmasks, seeded by a
greedy independent set.

Run: `python3.13 -P -s main.py`
