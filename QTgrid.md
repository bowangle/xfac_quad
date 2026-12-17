# QTgrid architecture

`qtgrid` represents a uniform grid without storing its points. It stores the geometry of each axis and computes coordinates and bit IDs on demand. A grid with 100 bits on one axis therefore does not allocate `2^100` entries.

**Use an integer index or a bit ID to identify a point exactly.** Use a coordinate to evaluate a function in physical space. At high resolution, two distinct indices can produce the same floating-point coordinate.

## Components

```text
QTGrid<Scalar, Sint>                 MultQTGrid<Scalar, Sint>
  └── one GridAxis                    ├── one GridAxis per dimension
                                      ├── bit offsets and cell volume
                                      └── contiguous columns for bulk getters
              │                                      │
              └──────────── shared operations ────────┘
                detail: axis arithmetic and ID encoding
                serialization: JSON reading and writing
```

| Header | Responsibility |
| --- | --- |
| [grid.h](include/QTgrid-quad/grid.h) | Public `QTGrid` and `MultQTGrid` APIs. Combines axis operations and defines which fields each grid saves. |
| [grid_detail.h](include/QTgrid-quad/grid_detail.h) | `detail::GridAxis`, validation, rounding, bit encoding, padding, precision warnings and cell-volume calculation. |
| [grid_json.h](include/QTgrid-quad/grid_json.h) | Shared JSON codecs, exact scalar representations and file I/O. |
| [grid_alias.h](include/QTgrid-quad/grid_alias.h) | Short names for 1D grids, such as `GridD_LL` (`double`, `long long`) and `GridQ_QI` (`float128`, `util::i128`). |

Include `<QTgrid-quad/grid.h>` for the public C++20 API. Applications do not need to construct `detail::GridAxis` or call the serialization helpers directly.

## Three representations of a point

Both grids expose the same six conversions. The integer index connects the coordinate calculation to the bit encoding:

```text
             coord_to_index          index_to_id
coordinate ─────────────────► index ──────────────► ID
           ◄─────────────────       ◄──────────────
             index_to_coord          id_to_index
```

`coord_to_id` and `id_to_coord` combine the two steps. The multidimensional implementation processes one axis at a time without allocating an intermediate index vector.

| Representation | `QTGrid` | `MultQTGrid` |
| --- | --- | --- |
| Coordinate | `Scalar` | `std::vector<Scalar>` |
| Index | `Sint` | `std::vector<Sint>` |
| ID | `std::vector<int>` | `std::vector<int>` |

```cpp
#include <QTgrid-quad/grid.h>
#include <cassert>
#include <vector>

int main() {
    qtgrid::QTGrid<double, long long> line(-1.0, 1.0, 3);
    // N = 8, dx = 0.25. An interior tie goes to the higher index.
    assert(line.coord_to_index(-0.375) == 3);
    assert(line.index_to_coord(3) == -0.25);
    assert(line.index_to_id(3) == std::vector<int>({1, 1, 0}));

    qtgrid::MultQTGrid<double, long long> plane({0, -4}, {4, 4}, {2, 3});
    const auto id = plane.coord_to_id({2, -1});
    assert(id == std::vector<int>({0, 1, 1, 1, 0}));
    assert(plane.id_to_index(id) == std::vector<long long>({2, 3}));
    assert(plane.id_to_coord(id) == std::vector<double>({2, -1}));
}
```

## Axis geometry and precision

An axis describes the half-open interval `[a, b)`. At construction, `N = 2^nBits` and `dx = (b - a) / N`. Valid indices are `0` through `N - 1`. A zero-bit axis has one point and contributes no bits to the ID.

`GridAxis` stores a reference point `(k_offset, x_ref)`. For an interior coordinate, the two mappings are:

```text
x = x_ref + Scalar(k - k_offset) * dx
k = k_offset + round((x - x_ref) / dx)
```

The subtraction and addition involving `k_offset` use **integer arithmetic**. Rounding chooses the higher index at an exact half-step, including for negative displacements. The inverse maps `a` to `0` and `b` to `N - 1`; `b` is not an extra grid point. A coordinate just outside the interval is accepted only if it is strictly less than half a step beyond the boundary.

The default reference is `(0, a)`. Passing only an offset to `QTGrid` derives the reference coordinate. On a symmetric interval, the constructor can subtract the midpoint as an integer before converting to `Scalar`. The five-argument constructor sets both values explicitly:

```cpp
using I = util::i128;
const I center = I(1) << 74;
qtgrid::QTGrid<double, I> centered(-1.0, 1.0, 75, center, 0.0);
const double x = centered.index_to_coord(center + 1);  // exactly one dx above zero
assert(centered.coord_to_index(x) == center + 1);
```

`Scalar` and `Sint` impose different limits:

- **Index capacity:** `N` itself must fit in `Sint`. The maximum width per axis is 62 bits for signed 64-bit `long long` and 126 bits for `util::i128`.
- **Coordinate precision:** `double`, `dd_128` and `float128` have 53, 106 and 113 significand bits, respectively. Whether adjacent coordinates are distinguishable also depends on the interval and reference. Centering improves local resolution, not precision across the entire axis.

Construction and padding validate the geometry. Conversions check external inputs, including index ranges, finite coordinates, ID lengths and binary digits. Precision risks trigger warnings rather than a blanket limit on `nBits`. For exact sampling when coordinates coincide, see [sampling grid IDs directly](README.md#sample-grid-ids-directly).

**Subnormal spacing:** A step that rounds to zero is rejected. A positive subnormal step can still round enough to make `N * dx` inconsistent with the interval. Rescale the coordinates if this occurs.

## Multidimensional layout

`MultQTGrid` takes equally sized, nonempty vectors of lower bounds, upper bounds and bit widths. Each axis uses its lower bound as the reference. An index is a tuple, not a flattened integer, so the complete ID can exceed the width of `Sint`.

Each axis contributes a contiguous block, **least-significant bit first**. For the `plane` example above:

```text
axis                  0       1
width                 2       3
index                 2       3
ID                  [0, 1 | 1, 1, 0]
bit offsets          0      2        5
```

`bitOffsets` holds prefix sums of the widths. Axis `i` uses `[bitOffsets[i], bitOffsets[i+1])`; the final offset is `get_tensorLen()`. `std::span` gives each axis a view of its block without copying bits. Equal-width axes match the [Tucker-tree node order](README.md#tucker-tree-nodes-and-grid-bits) without a permutation.

- `get_axis(i)` returns a const reference to one axis. `get_a()`, `get_b()`, `get_nBits()`, `get_N()` and `get_dx()` return const references to contiguous vectors. Keeping these columns alongside the axes costs storage but avoids rebuilding vectors on each read. Bind with `const auto&` to avoid copying them.
- `delta_volume()` returns the **cell** volume, not the domain volume. It is `dx` in 1D and the product of all axis spacings in multiple dimensions. The product is computed once with a separate mantissa and exponent so large and small factors can cancel without overflowing an intermediate product.

## Padding and the dual grid

Only `QTGrid` exposes padding. Both operations add one bit and double `N`. They check representability before changing the axis.

| Operation | Geometry | Same physical point | Change to its LSB-first ID |
| --- | --- | --- | --- |
| `update_padding_1h_bit()` | Keep `a` and `dx`; extend `b` to `a + 2*N*dx` using the old `N`. | `k` stays `k` | Append `0` |
| `update_padding_1l_bit()` | Keep the interval; halve `dx` and double `k_offset`. | `k` becomes `2*k` | Prepend `0` |

Both operations use the stored step rather than recomputing it from a rounded endpoint. `x_ref` stays fixed.

`build_dual_grid(centered)` returns a new grid with the same bit width and frequency spacing `df = 2*pi / (b - a)`. The default centers the frequency interval on zero. Passing `false` starts it at zero.

## JSON persistence

`save_json(base)` writes two files. Load either one by passing its full filename to the corresponding grid constructor. When changing scalar precision, prefer the `_E.json` file.

| Grid | Numeric fields for compatibility | Decimal text fields |
| --- | --- | --- |
| `QTGrid` | `<base>_grid.json` | `<base>_grid_E.json` |
| `MultQTGrid` | `<base>_multgrid.json` | `<base>_multgrid_E.json` |

Both loaders compute `dx = (b - a) / 2^nBits` from the loaded bounds in the destination precision. The 1D writer still includes `dx` for compatibility, but the loader ignores it. After high-bit padding, rounding of the saved upper bound can make the recomputed spacing differ slightly from the in-memory step.

A 1D grid also saves `k_offset` and `x_ref` to preserve reference placement. Legacy files may omit both; supplying only one is invalid. The multidimensional loader reconstructs the axes, offsets and cell volume from the saved arrays.

`k_offset` is written as decimal text to preserve 128-bit integers. Both files store the high and low components of `dd_128` in `dd128_exact`. For `float128`, the numeric file includes `float128_exact`; the `_E` file already contains decimal strings. The loader prefers the matching exact representation when available.

## Tests

See [test_grid.cpp](test/QTgrid-quad/test_grid.cpp) and [test_multigrid.cpp](test/QTgrid-quad/test_multigrid.cpp). From the repository root, with tests enabled in an existing CMake build:

```sh
cmake --build build --target qtgrid_test_grid qtgrid_test_multigrid
bash run_test_qtgrid.sh
```
