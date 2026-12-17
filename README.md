# xfac_quad

Quad-precision fork of [xfac](https://github.com/your-org/xfac).

Adds `float128` and `dd_128` support alongside `double`.  
Tests are split per type to reduce compilation memory.

The same project provides grids in `include/QTgrid-quad/`, numerical headers in
`include/xfac_quad/`, and high-level fitting headers in `include/xfac_quad_runner/`.
Their tests live in the corresponding directories under `test/`.

## Tucker-tree nodes and grid bits

`xfac_quad::makeTuckerTree(dim, nBit)` assigns **one contiguous node block per
continuous variable**. Variable `i`, bit `k`, uses physical node `i*nBit + k`;
bit zero is the least-significant bit. Artificial junction nodes follow the
`dim*nBit` physical nodes. All variables share the supplied `nBit` count.

For example, `makeTuckerTree(2, 3)` produces:

```text
node ID:           0   1   2   3   4   5
physical bit:      x0  x1  x2  y0  y1  y2
branch 0 nodes:   [0, 1, 2], attachment 5
branch 1 nodes:   [3, 4, 5], attachment 2

-----
|   |
2-  5-
|   |
1-  4-
|   |
0-  3-
```

This matches `qtgrid::MultQTGrid` when each variable has `nBit` bits.
`TensorTree::eval(id)` selects `id[node]` at physical node `node`, and
the coordinate-based `TTCI_runner` passes that vector to `grid.id_to_coord(id)`. Consequently,
`tree.eval(grid.coord_to_id(coords))` needs no bit permutation. Node IDs and
variable indices remain distinct: `branches[i].nodes[k]` identifies the node
for bit `k` of variable `i`.

**Compatibility:** older versions used interleaved IDs `i + k*dim`, as does
the original `xfac::grid::Quantics` in unfused mode. Remove old interleaved-to-grouped
relabeling from callers of the updated builder. Loading a previously saved tree
preserves its stored numbering and metadata; it does not migrate it to the new
convention. Such trees retain their original bit-assignment requirements.

## Control a fit one iteration at a time

`TCI2_1D_Runner` and `TTCI_runner` own the active cross interpolation. Use
`fit()` for a complete run, or separate initialization, iteration and output:

```cpp
#include <xfac_quad_runner/xf-qd-runner.hpp>

using namespace xfac_quad_runner;
TCI2_1D_Runner<double, long long> runner(
    {0.0, 1.0, 20}, {20, 10, 64}, [](double x) { return 1.0 + x * x; });

runner.prepare();
auto& ci = runner.tci();             // reference, not a copy
runner.iterate(2);                   // two iterations with runner logging
const auto report = runner.finalize("checkpoint", false, 128);

ci.param.bondDim = 128;              // change the live algorithm
for (int i = 0; i < 8 && !ci.isDone(); ++i)
    ci.iterate();                     // direct access, no runner logging
ci.makeCanonical();
runner.finalize("result", true, 1000);
```

- `prepare(additional_pivots, cond, verbose)` initializes a fresh CI. The
  optional coordinate predicate filters pivots, not function evaluations.
  The grid must have at least two bits in total. Keep callbacks thread-safe;
  anything captured by reference must outlive its use by the CI.
- `tci()` returns the live `TensorCI2` or `TensorTreeCI`. Calling it, `iterate()`
  or `finalize()` before preparation throws `std::logic_error`. One iteration
  is a half sweep for the train and a full DFS sweep for the tree. `isDone()`
  and `makeCanonical()` in the example are specific to `TensorCI2`.
- `finalize(prefix, do_save, nb_point_res)` always writes `prefix.tt` and
  returns the error report. `do_save=true` also writes the grid and error
  samples. In 1D, pass discontinuity positions and an optional left-limit
  callback after the sample count to write endpoint and discontinuity metadata.
  A snapshot does not discard the CI, so iteration can continue afterwards.
- A successful new `prepare()` or `fit()` replaces the CI and invalidates
  previous references. The internal xfac cache belongs to the CI; the runner
  cache and call counters belong to the runner. `fit()` still runs `nb_iter`
  iterations and leaves the result accessible via `tci()`.

## Sample grid IDs directly

Use `from_id` when distinct grid IDs can round to the same physical coordinate.
Both runners pass the original bits to the callback, with the same caching and
call counters as the coordinate constructors:

```cpp
using namespace xfac_quad_runner;
using Scalar = std::complex<double>;
auto sample = [](const std::vector<int>& id) { return Scalar(1 + id[0]); };
auto line = TCI2_1D_Runner<Scalar, util::i128>::from_id(grid, params, sample);
auto tree_runner = TTCI_runner<Scalar, util::i128>::from_id(mgrid, tree, tree_params, sample);
```

Bits are least significant first within each axis. The callback must be pure
and thread-safe. `fit()` still takes additional pivots and predicates in
coordinate space; `params.pivot1` is an ID. The 1D ID runner rejects nonempty
`E_discontinuity` because the metadata requires `f(b)` outside the half-open grid.

## Print a tree

Call `tree.print()` to write to standard output, or `tree.print(out)` to write
to an output stream. For example:

```cpp
const auto tree = xfac_quad::makeTuckerTree(4, 2);
tree.print();
```

```text
----8---9----
|   |   |   |
1-  3-  5-  7-
|   |   |   |
0-  2-  4-  6-
```

Numbers identify nodes. A short trailing `-` marks a physical leg; horizontal
and vertical lines between nodes are bonds. Junctions have no physical-leg
marker. Branches hang downward in their metadata order, from the attachment
endpoint to the leaf (bit zero at the bottom). Spacing grows only as needed
for multi-digit IDs and optional leg labels. The output supports 20 variables
and beyond without a hard-coded branch limit or line wrapping.

Optionally supply physical-leg labels indexed by **node ID**, not by branch
or position in a traversal:

```cpp
const auto two_variable_tree = xfac_quad::makeTuckerTree(2, 3);
const std::vector<std::string> labels{"x0", "x1", "x2", "y0", "y1", "y2"};
two_variable_tree.print(labels);  // Or print(labels, out) / print(out, labels).
```

```text
-------
|     |
2-x2  5-y2
|     |
1-x1  4-y1
|     |
0-x0  3-y0
```

For the opposite bit convention, pass `{"x2", "x1", "x0", "y2", "y1", "y0"}`.
Labels only describe the existing grid ordering; printing does not reorder nodes
or tensor indices. An empty list keeps the original unlabeled output. Otherwise,
the list must contain an entry for every physical node ID; empty entries leave
that leg unnamed, and entries for nonphysical nodes are ignored. For sparse IDs,
include unused entries up to the largest physical node ID. Labels must not contain
line breaks or tabs.

Trees without compatible branch metadata are drawn downward from `root`.
Dummy legs are omitted, and printing does not modify the topology.

## Build

```bash
bash ./compile.sh      # builds all three suites with the root CMakeLists.txt
```

## Run tests

```bash
./run_test.sh                   # all three suites
./run_test.sh -slow             # all suites, including core benchmarks
./run_test_qtgrid.sh            # grids only
./run_test_xfac_quad.sh         # numerical core only (-slow also supported)
./run_test_xfac_quad_runner.sh  # runner only
```
