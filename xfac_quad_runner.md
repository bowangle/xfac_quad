# xfac_quad_runner: fitting and controlling a live TCI

The runner connects a [quantics grid](QTgrid.md) to a tensor cross interpolation (TCI) algorithm. It owns the grid, sampling callback, cache policy and active interpolation. You can let `fit()` run a fixed number of iterations or control the algorithm yourself between `prepare()` and `finalize()`.

**To continue a fit, call `iterate()`, not `prepare()` or `fit()`.** `finalize()` writes a snapshot and returns an error report without discarding the active TCI.

## Choose a runner

| | Tensor train | Tensor tree |
| --- | --- | --- |
| Runner | `TCI2_1D_Runner<Scalar, Sint>` | `TTCI_runner<Scalar, Sint>` |
| Grid | `qtgrid::QTGrid<Real, Sint>` | `qtgrid::MultQTGrid<Real, Sint>` |
| Settings | `TCI2_1D_runner_param<Scalar>` | `ttci_runner_param<Scalar>` |
| Coordinate callback | `Scalar(Real)` | `Scalar(std::vector<Real>)` |
| `tci()` returns a reference to | `xfac_quad::TensorCI2<Scalar>` | `xfac_quad::TensorTreeCI<Scalar>` |
| One `iterate()` | One half sweep | One full depth-first traversal |
| `finalize()` returns | `TTErrorOnGrid<Real>` | `TTreeErrorOnGrid<Real>` |

`Scalar` is the function value type: `double`, `dd_128`, `float128` or their `std::complex` counterparts. `Real` is its real component type. `Sint` is the integer index type, usually `long long` or `util::i128`. Both runners require **at least two bits in total**. Each bit is a physical tensor index of dimension two.

## 1D: inspect, checkpoint and continue

This C++20 example fits a function on `[0, 1)`, saves an intermediate result and increases the bond dimension without rebuilding the interpolation.

```cpp
#include <xfac_quad_runner/xf-qd-runner.hpp>
#include <iostream>

int main() {
    using namespace xfac_quad_runner;
    qtgrid::QTGrid<double, long long> grid(0.0, 1.0, 20);
    TCI2_1D_runner_param<double> params(20, 10, 32, {.fullPiv = true});
    TCI2_1D_Runner<double, long long> runner(
        grid, params, [](double x) { return 1.0 + x * x; });

    runner.prepare({0.5});              // additional pivot in physical coordinates
    auto& ci = runner.tci();            // reference to the live TensorCI2
    runner.iterate(2);                  // two half sweeps with runner logging
    const auto first = runner.finalize("checkpoint", false, 128);

    ci.param.bondDim = 64;
    for (int i = 0; i < 8 && !ci.isDone(); ++i)
        ci.iterate();                   // direct algorithm call, no runner logging
    ci.makeCanonical();

    const auto last = runner.finalize("result", true, 1000);
    std::cout << first.abs_abs_max << " -> " << last.abs_abs_max << '\n';
    std::cout << ci.tt.eval(grid.coord_to_id(0.25)) << '\n';
}
```

`isDone()` and `makeCanonical()` are `TensorCI2` methods, not part of the shared runner API. To compare errors on the same sample set, use the same `nb_point_res` for both snapshots.

## Multidimensional: run a fixed number of iterations

The tree runner also supports a single physical variable. For multiple variables, a grid ID contains one contiguous block per axis, least-significant bit first. For equal bit widths, `makeTuckerTree(dim, bits)` already uses [the corresponding node order](README.md#tucker-tree-nodes-and-grid-bits).

```cpp
#include <xfac_quad_runner/xf-qd-runner.hpp>
#include <iostream>

int main() {
    using namespace xfac_quad_runner;
    qtgrid::MultQTGrid<double, long long> grid({0, 0}, {1, 1}, {6, 6});
    auto tree = xfac_quad::makeTuckerTree(2, 6);
    ttci_runner_param<double> params(4, 16, {.fullPiv = true});
    TTCI_runner<double, long long> runner(grid, tree, params,
        [](const std::vector<double>& x) { return 1.0 + x[0] * x[1]; });

    runner.fit({{0.5, 0.5}}, false, true, "plane", 256);
    auto& ci = runner.tci();            // still available after fit()
    std::cout << ci.tt.eval(grid.coord_to_id({0.25, 0.5})) << '\n';
    runner.iterate();                   // one more full tree sweep
    runner.finalize("plane_next", true, 256);
}
```

The number of physical tree nodes must equal `grid.get_tensorLen()`, the sum of all axis widths. Artificial junctions do not count. For unequal widths, supply a topology whose physical node numbering matches the grid's bit blocks.

## Session lifecycle

```text
construct ──► prepare() ──► live TCI ◄──► iterate() or tci().iterate()
                               │  ▲
                               └──┘ finalize() writes a snapshot
```

| Call | Effect |
| --- | --- |
| `prepare(additional_pivot = {}, cond = {}, verbose = true)` | Converts additional pivots to IDs, constructs and initializes a fresh CI, and returns it by reference. Initialization itself samples the function. |
| `tci()` | Returns the current CI by mutable or const reference. Its `tt` member is the approximation. |
| `iterate(count = 1)` | Runs exactly `count` algorithm iterations, with optional logging. Negative counts are rejected. |
| `finalize(prefix = "", do_save = false, nb_point_res = 1000)` | Writes the approximation, evaluates the error and returns the report. The 1D overload also accepts discontinuity metadata. |
| `fit(additional_pivot, verbose, do_save, prefix, nb_point_res, ...)` | Calls `prepare()`, `iterate(tci_param.nb_iter)` and `finalize()`. Returns `void`. Only the first argument is required; pass `{}` for no additional pivots. |

Calling `tci()`, `iterate()` or `finalize()` before initialization throws `std::logic_error`. Use `auto&`, not `auto`, for the live CI. A new successful `prepare()` replaces the CI and **invalidates previous references**. `fit()` does the same during its preparation phase. If construction or pivot initialization fails, the previous CI remains available.

The runner is neither copyable nor movable. Do not retain its CI references or sampling closures after the runner is destroyed. `runner.tci_param` holds the original settings; changing `runner.tci().param.bondDim` affects the current session only.

## Sampling, pivots and precision

By default, the sampler converts each ID to a physical coordinate before invoking the callback. At high resolution, distinct grid points can share a floating-point coordinate. Use `from_id()` when the function must distinguish them. Its callback receives `const std::vector<int>&` in the original bit order.

```cpp
#include <xfac_quad_runner/xf-qd-runner.hpp>
#include <cassert>

int main() {
    using namespace xfac_quad_runner;
    using I = util::i128;
    using Runner = TCI2_1D_Runner<double, I>;
    qtgrid::QTGrid<double, I> grid(0, 1, 75);
    const I k = I(1) << 74;
    const auto first = grid.index_to_id(k);
    const auto next = grid.index_to_id(k + 1);
    TCI2_1D_runner_param<double> params(75, 2, 4, {.pivot1 = first});
    auto runner = Runner::from_id(grid, params,
        [](const std::vector<int>& id) { return 1.0 + id[0]; });

    assert(grid.id_to_coord(first) == grid.id_to_coord(next));
    assert(runner.function_id(first) == 1.0);
    assert(runner.function_id(next) == 2.0);
    runner.fit({}, false, false, "bits", 128);
}
```

For a tree, use `TTCI_runner<Scalar, Sint>::from_id(grid, tree, params, sample)`. In both modes:

- `params.pivot1` is a binary **ID**. An empty vector selects the all-zero ID. The function must be nonzero there and the pivot must satisfy `cond`. If the function vanishes at the lower bound, choose a different first pivot; an additional pivot does not replace it.
- `additional_pivot` contains **coordinates**, even for `from_id()`. Use `ci.addPivotsAllBonds(ids)` directly to supply exact additional IDs. For a train, consider `ci.makeCanonical()` after adding pivots.
- `cond` is a coordinate predicate that filters **pivots**, not function evaluations. The callback must also work outside the accepted pivot set. In `fit()`, `cond` is the last argument, after the optional 1D metadata arguments.
- Sampling callbacks must be pure and thread-safe. Keep data captured by reference alive while the callback or predicate is in use. Neither callbacks nor predicates may let exceptions escape an OpenMP worker: the process can terminate instead of returning an error to the caller.

## Parameters, caches and logging

The 1D settings constructor takes `(nBit, nb_iter, bondDim, options)`. `nBit` must match the grid. Tree settings take `(nb_iter, bondDim, options)` because the grid supplies the widths. `nb_iter` controls `fit()` only; manual iteration is not capped by it.

Options, in C++20 designated-initializer order, are `reltol` (default `100 * epsilon` of `Real`), `pivot1`, `fullPiv` (default `false`), `nRookIter` (default `3`) and `cache` (default `CacheLevel::xfac`). `fullPiv = true` searches the full pivot matrix instead of using rook pivoting. Save settings with `params.save(path)` and reload with the settings constructor `(path, pivot1)`. The first pivot, grid, topology and live algorithm state are not stored in the parameter file.

| Cache level | What is reused |
| --- | --- |
| `CacheLevel::none` | Every request reaching the sampler invokes the callback. |
| `CacheLevel::xfac` | The active CI caches tensor evaluations. A new `prepare()` creates a fresh cache. Direct `function_id()` calls and error sampling bypass this cache. |
| `CacheLevel::runner` | A 64-shard cache keyed by ID is shared by the CI, direct sampling and error reports. It survives repeated `prepare()` calls on the same runner. |

`counter.load()` counts callback invocations through the sampler; `counter_cached.load()` counts runner-cache hits only. Both accumulate over the runner's lifetime. Concurrent misses can compute the same ID more than once because user code runs outside the cache lock. The counts logged during `finalize()` precede that snapshot's error sampling.

`verbose = false` silences runner output to `std::cout`, not an optional `spdlog` logger passed to the constructor. The logged `pivotError.back()` is the **historical maximum at the highest recorded rank**, not the residual of the latest sweep. Use the error report to assess sampled accuracy.

## Output and error reports

**`do_save = false` still writes `<prefix>.tt`.** Use a nonempty prefix and create its parent directory first. Reusing the prefix overwrites the corresponding files. To inspect the model without writing files, evaluate `runner.tci().tt` directly.

| File | Written when | Contents |
| --- | --- | --- |
| `<prefix>.tt` | Every finalization | Complex train cores, or tree topology and cores. This is an approximation, not a resumable CI session. |
| `<prefix>_error.dat` | `do_save = true` | Sample coordinates (`l_point`), reference values (`l_ref`) and predictions (`l_tt`). |
| `<prefix>_grid.json`, `<prefix>_grid_E.json` | 1D, `do_save = true` | Grid geometry and precision metadata. |
| `<prefix>_multgrid.json`, `<prefix>_multgrid_E.json` | Tree, `do_save = true` | Multidimensional grid geometry. |
| `<prefix>_f_values.json` | 1D, nonempty `E_discontinuity` | `f(b)`, discontinuity positions and values. Independent of `do_save`. Reusing the prefix for a 1D snapshot without discontinuities removes the old metadata file. |

For 1D discontinuities, pass `E_discontinuity` and optionally `left_limit` after `nb_point_res`. The latter supplies one-sided values for metadata only; otherwise the original callback is used. `from_id()` rejects this option because the half-open grid has no ID for `b`. Read the file with `load_fvalues_from_json<Complex>(path)`.

`nb_point_res` must be positive. The 1D report samples evenly from integer index `0` to `N - 1`, rounding ties upward. A single sample uses index `0`; requesting more samples than points repeats indices. Both the reference and the approximation use the exact same ID. The tree report uses `floor(nb_point_res / 2)` Halton points followed by uniformly sampled bit IDs with seed 42. Both reports record the actual grid coordinates, which may coincide for distinct IDs.

`abs_abs_max` is the largest sampled `|reference - prediction|`. `abs_rel_max` divides by `|reference|`; at zero reference an exact match gives zero and a mismatch gives infinity. These are sample statistics, not error bounds over the whole grid.

## Implementation map

| Header | Responsibility |
| --- | --- |
| [xf-qd-runner.hpp](include/xfac_quad_runner/xf-qd-runner.hpp) | Public runners and `RunnerBase`: CI ownership, initialization, iteration and snapshots. |
| [xf-qd-sampler.hpp](include/xfac_quad_runner/xf-qd-sampler.hpp) | `GridSampler`: coordinate and ID callbacks, runner cache and counters. |
| [xf-quad-param.hpp](include/xfac_quad_runner/xf-quad-param.hpp) | Settings, cache policy and parameter JSON. |
| [xf-qd-output.hpp](include/xfac_quad_runner/xf-qd-output.hpp) | Error sampling, summary statistics and report files. |
| [xf-qd-json.hpp](include/xfac_quad_runner/xf-qd-json.hpp) | 1D discontinuity metadata and high-precision value parsing. |

The numerical algorithms live in [tensor_ci_2.h](include/xfac_quad/tensor/tensor_ci_2.h) and [tensor_tree_ci.hpp](include/xfac_quad/tree/tensor_tree_ci.hpp). See the [runner tests](test/xfac_quad_runner/) for lifecycle, caching, serialization and determinism checks. After building the test targets, run `./run_test_xfac_quad_runner.sh` from the repository root.
