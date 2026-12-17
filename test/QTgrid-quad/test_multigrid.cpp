#include <cassert>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>
#include "type_double_double.h"
#include <QTgrid-quad/grid.h>
#include "type_int128.h"
#include "type_float128_boost.h"
#include <QTgrid-quad/grid_alias.h>

using namespace qtgrid;

// --- convenience MultQTGrid aliases (matching QTGrid aliases in grid_alias.h) ---
template <typename Scalar, typename Sint>
using MultGrid = MultQTGrid<Scalar, Sint>;

using MultGridD_LL = MultQTGrid<double, long long>;
using MultGridD_QI = MultQTGrid<double, util::i128>;
using MultGridQ_LL = MultQTGrid<float128, long long>;
using MultGridQ_QI = MultQTGrid<float128, util::i128>;
using MultGridDD_LL = MultQTGrid<dd_128, long long>;
using MultGridDD_QI = MultQTGrid<dd_128, util::i128>;


template <typename Grid>
void test_one_multigrid_roundtrip(const char* name, std::vector<int> nBits) {
    int dim = static_cast<int>(nBits.size());
    std::cout << "[TEST] " << name << " dim=" << dim << " nBits=[";
    for (size_t i = 0; i < nBits.size(); ++i) {
        if (i > 0) std::cout << ",";
        std::cout << nBits[i];
    }
    std::cout << "]\n";

    using Scalar = typename Grid::scalar_type;

    std::vector<Scalar> a(dim, Scalar(-5));
    std::vector<Scalar> b(dim, Scalar(10));
    Grid g(a, b, nBits);

    std::vector<Scalar> x(dim, Scalar(1.25));

    std::cout << std::scientific << std::setprecision(std::numeric_limits<Scalar>::max_digits10);
    std::cout << "a=[";
    for (int i = 0; i < dim; ++i) { if (i > 0) std::cout << ","; std::cout << g.get_axis(i).a; }
    std::cout << "]\n";
    std::cout << "b=[";
    for (int i = 0; i < dim; ++i) { if (i > 0) std::cout << ","; std::cout << g.get_axis(i).b; }
    std::cout << "]\n";
    std::cout << "N=[";
    for (int i = 0; i < dim; ++i) { if (i > 0) std::cout << ","; std::cout << g.get_axis(i).N; }
    std::cout << "]\n";
    std::cout << "tensorLen=" << g.get_tensorLen() << "\n";

    auto bits = g.coord_to_id(x);
    auto x2 = g.id_to_coord(bits);
    const auto indices = g.coord_to_index(x);
    assert(g.index_to_id(indices) == bits);
    assert(g.id_to_index(bits) == indices);
    assert(g.index_to_coord(indices) == x2);

    auto bits_2 = g.coord_to_id(x2);
    auto x3 = g.id_to_coord(bits_2);

    std::cout << "x =[";
    for (int i = 0; i < dim; ++i) { if (i > 0) std::cout << ","; std::cout << x[i]; }
    std::cout << "]\n";
    std::cout << "x2=[";
    for (int i = 0; i < dim; ++i) { if (i > 0) std::cout << ","; std::cout << x2[i]; }
    std::cout << "]\n";
    std::cout << "x3=[";
    for (int i = 0; i < dim; ++i) { if (i > 0) std::cout << ","; std::cout << x3[i]; }
    std::cout << "]\n";

    if constexpr (std::is_same_v<Scalar, double>) {
        for (int i = 0; i < dim; ++i)
            assert(std::abs(double(x2[i] - x3[i])) < 1e-6);
    }
}


void test_multigrid_roundtrip() {
    // Each axis uses its own LSB-first slice, including zero-bit axes.
    const MultGridD_LL grid({0, 5, -4}, {4, 6, 4}, {2, 0, 3});
    const std::vector<long long> indices{2, 0, 3};
    const std::vector<int> bits{0, 1, 1, 1, 0};
    const std::vector<double> xs{2, 5, -1};
    assert(grid.index_to_id(indices) == bits);
    assert(grid.id_to_index(bits) == indices);
    assert(grid.index_to_coord(indices) == xs);
    assert(grid.coord_to_index(xs) == indices);
    assert(grid.coord_to_id(xs) == bits);
    assert(grid.id_to_coord(bits) == xs);

    // dim=1 (should behave like QTGrid)
    test_one_multigrid_roundtrip<MultGridD_LL>("MultGridD_LL", {8});
    test_one_multigrid_roundtrip<MultGridD_QI>("MultGridD_QI", {8});
    test_one_multigrid_roundtrip<MultGridQ_LL>("MultGridQ_LL", {8});
    test_one_multigrid_roundtrip<MultGridQ_QI>("MultGridQ_QI", {8});
    test_one_multigrid_roundtrip<MultGridDD_LL>("MultGridDD_LL", {8});
    test_one_multigrid_roundtrip<MultGridDD_QI>("MultGridDD_QI", {8});

    // dim=2, equal bits
    test_one_multigrid_roundtrip<MultGridD_LL>("MultGridD_LL", {8, 8});
    test_one_multigrid_roundtrip<MultGridD_QI>("MultGridD_QI", {8, 8});
    test_one_multigrid_roundtrip<MultGridQ_LL>("MultGridQ_LL", {8, 8});
    test_one_multigrid_roundtrip<MultGridQ_QI>("MultGridQ_QI", {8, 8});
    test_one_multigrid_roundtrip<MultGridDD_LL>("MultGridDD_LL", {8, 8});
    test_one_multigrid_roundtrip<MultGridDD_QI>("MultGridDD_QI", {8, 8});

    // dim=3, equal bits
    test_one_multigrid_roundtrip<MultGridD_LL>("MultGridD_LL", {8, 8, 8});
    test_one_multigrid_roundtrip<MultGridQ_QI>("MultGridQ_QI", {8, 8, 8});
    test_one_multigrid_roundtrip<MultGridDD_QI>("MultGridDD_QI", {8, 8, 8});

    // dim=2, unequal bits
    test_one_multigrid_roundtrip<MultGridD_LL>("MultGridD_LL", {10, 6});
    test_one_multigrid_roundtrip<MultGridD_QI>("MultGridD_QI", {10, 6});
    test_one_multigrid_roundtrip<MultGridQ_QI>("MultGridQ_QI", {10, 6});
    test_one_multigrid_roundtrip<MultGridDD_QI>("MultGridDD_QI", {10, 6});

    // dim=3, unequal bits
    test_one_multigrid_roundtrip<MultGridD_LL>("MultGridD_LL", {12, 8, 4});
    test_one_multigrid_roundtrip<MultGridQ_QI>("MultGridQ_QI", {12, 8, 4});
    test_one_multigrid_roundtrip<MultGridDD_QI>("MultGridDD_QI", {12, 8, 4});

    // large nBits (still < 64, safe for double)
    test_one_multigrid_roundtrip<MultGridD_LL>("MultGridD_LL", {30});
    test_one_multigrid_roundtrip<MultGridD_QI>("MultGridD_QI", {30});
    test_one_multigrid_roundtrip<MultGridD_LL>("MultGridD_LL", {30, 30});
    test_one_multigrid_roundtrip<MultGridD_QI>("MultGridD_QI", {30, 30});

    test_one_multigrid_roundtrip<MultGridD_LL>("MultGridD_LL", {48});
    test_one_multigrid_roundtrip<MultGridD_QI>("MultGridD_QI", {48});
    test_one_multigrid_roundtrip<MultGridQ_QI>("MultGridQ_QI", {48});
    test_one_multigrid_roundtrip<MultGridDD_QI>("MultGridDD_QI", {48});

    test_one_multigrid_roundtrip<MultGridQ_QI>("MultGridQ_QI", {63});
    test_one_multigrid_roundtrip<MultGridDD_QI>("MultGridDD_QI", {63});

    test_one_multigrid_roundtrip<MultGridQ_QI>("MultGridQ_QI", {100});
    test_one_multigrid_roundtrip<MultGridDD_QI>("MultGridDD_QI", {100});
}


template <typename Scalar, typename Sint>
void test_multigrid() {
    std::vector<Scalar> a = {Scalar(-5.), Scalar(0.)};
    std::vector<Scalar> b = {Scalar(10.), Scalar(1.)};
    std::vector<int> nBits = {15, 10};

    MultQTGrid<Scalar, Sint> grid(a, b, nBits);

    std::cout << "[test_multigrid] dim=" << grid.get_dim()
              << " tensorLen=" << grid.get_tensorLen()
              << " deltaVolume=" << grid.delta_volume() << "\n";

    assert(grid.get_dim() == 2);
    assert(grid.get_tensorLen() == 25);
    assert(grid.get_a() == a && grid.get_b() == b && grid.get_nBits() == nBits);
    static_assert(std::is_same_v<decltype(grid.get_a()), const std::vector<Scalar>&>);
    static_assert(std::is_same_v<decltype(grid.get_b()), const std::vector<Scalar>&>);
    static_assert(std::is_same_v<decltype(grid.get_nBits()), const std::vector<int>&>);
    static_assert(std::is_same_v<decltype(grid.get_N()), const std::vector<Sint>&>);
    static_assert(std::is_same_v<decltype(grid.get_dx()), const std::vector<Scalar>&>);
    const auto& counts = grid.get_N();
    const auto& steps = grid.get_dx();
    for (int i = 0; i < grid.get_dim(); ++i) {
        const QTGrid<Scalar, Sint> single(a[i], b[i], nBits[i]);
        const auto& axis = grid.get_axis(i);
        assert(axis.a == single.get_a() && axis.b == single.get_b());
        assert(axis.nBits == single.get_nBits() && axis.N == single.get_N());
        assert(axis.dx == single.get_dx() && steps[i] == axis.dx && counts[i] == axis.N);
        assert(axis.k_offset == single.get_k_offset() && axis.x_ref == single.get_x_ref());
        assert(axis.index_to_coord(3) == single.index_to_coord(3));
        assert(axis.coord_to_index(single.index_to_coord(3)) == 3);
    }
}


template <typename Scalar, typename Sint>
void test_save_load_roundtrip_multigrid() {
    std::vector<Scalar> a = {Scalar(-5.0), Scalar(0.0), Scalar(2.0)};
    std::vector<Scalar> b = {Scalar(10.0), Scalar(1.0), Scalar(8.0)};
    std::vector<int> nBits = {15, 10, 8};

    MultQTGrid<Scalar, Sint> grid(a, b, nBits);

    // ---------------- SAVE ----------------
    std::string filename = "multigrid_test";
    grid.save_json(filename);

    // ---------------- LOAD (exact) ----------------
    MultQTGrid<Scalar, Sint> grid2(filename + "_multgrid_E.json");

    // ---------------- CHECKS ----------------

    auto almost_equal = [](Scalar x, Scalar y) {
        using std::abs;
        using boost::multiprecision::abs;
        return abs(x - y) < Scalar(1e-12);
    };

    assert(grid.get_dim() == grid2.get_dim());
    std::cout << "dim: " << grid.get_dim() << " vs " << grid2.get_dim() << "\n";

    for (int i = 0; i < grid.get_dim(); ++i) {
        const auto& original = grid.get_axis(i);
        const auto& loaded = grid2.get_axis(i);
        assert(almost_equal(original.a, loaded.a));
        assert(almost_equal(original.b, loaded.b));
        assert(original.nBits == loaded.nBits);
        assert(loaded.N == (Sint(1) << loaded.nBits));
        assert(almost_equal(original.dx, loaded.dx));
    }

    // roundtrip a point through both grids
    std::vector<Scalar> x = {Scalar(1.25), Scalar(0.5), Scalar(5.5)};
    auto bits1 = grid.coord_to_id(x);
    auto bits2 = grid2.coord_to_id(x);

    assert(static_cast<int>(bits1.size()) == grid.get_tensorLen());
    assert(static_cast<int>(bits2.size()) == grid2.get_tensorLen());
    for (size_t i = 0; i < bits1.size(); ++i)
        assert(bits1[i] == bits2[i]);

    auto x1r = grid.id_to_coord(bits1);
    auto x2r = grid2.id_to_coord(bits2);
    for (int i = 0; i < grid.get_dim(); ++i)
        assert(almost_equal(x1r[i], x2r[i]));

    std::cout << "MultQTGrid save/load roundtrip test PASSED\n";
}

template <typename Sint>
void test_dd128_exact_save_load_roundtrip_multigrid()
{
    const dd_128 pi_value = pi<dd_128>();
    const std::vector<dd_128> a = {
        pi_value / dd_128(8),
        pi_value / dd_128(7),
        pi_value / dd_128(6)
    };
    const std::vector<dd_128> b = {
        pi_value / dd_128(4),
        pi_value / dd_128(3),
        pi_value / dd_128(2)
    };
    const std::vector<int> nBits = {15, 10, 8};

    MultQTGrid<dd_128, Sint> original(a, b, nBits);
    const std::string filename = "multigrid_dd128_exact_test";
    original.save_json(filename);

    // Both compatibility files carry the exact dd_128 representation.
    MultQTGrid<dd_128, Sint> loaded(filename + "_multgrid.json");
    MultQTGrid<dd_128, Sint> loaded_E(filename + "_multgrid_E.json");

    auto check_exact = [&](const MultQTGrid<dd_128, Sint>& candidate) {
        assert(candidate.get_dim() == original.get_dim());
        assert(candidate.get_a() == original.get_a());
        assert(candidate.get_b() == original.get_b());
        assert(candidate.get_nBits() == original.get_nBits());
        assert(candidate.get_N() == original.get_N());
        assert(candidate.get_dx() == original.get_dx());
        assert(candidate.get_tensorLen() == original.get_tensorLen());
        assert(candidate.delta_volume() == original.delta_volume());
    };

    check_exact(loaded);
    check_exact(loaded_E);

    // Explicitly verify that every bound exercises the low component.
    for (std::size_t i = 0; i < a.size(); ++i) {
        assert(a[i].x[1] != 0.0);
        assert(b[i].x[1] != 0.0);
    }

    std::cout << "MultQTGrid dd_128 exact hi/lo roundtrip test PASSED\n";
}


template <typename Grid>
void expect_invalid_json(const std::string& path) {
    try {
        Grid bad(path);
        assert(false && "invalid grid JSON accepted");
    } catch (const std::runtime_error&) {}
}

void test_multigrid_json_fields() {
    const auto radius = pi<float128>();
    const MultGridQ_QI grid({-radius, 0}, {radius, radius / 3}, {60, 12});
    grid.save_json("multigrid_quad");
    for (const char* path : {"multigrid_quad_multgrid.json", "multigrid_quad_multgrid_E.json"}) {
        const MultGridQ_QI loaded(path);
        assert(loaded.get_a() == grid.get_a() && loaded.get_b() == grid.get_b());
        assert(loaded.get_dx() == grid.get_dx());
        assert(loaded.delta_volume() == grid.delta_volume());
    }

    const std::string path = "multigrid_legacy.json";
    std::ofstream(path) << R"({"a":[0,"-1"],"b":["1",2],"nBits":[3,4]})";
    const MultGridD_LL legacy(path);
    assert(legacy.get_a() == std::vector<double>({0, -1}));
    assert(legacy.get_b() == std::vector<double>({1, 2}));
    std::ofstream(path) << R"({"a":[9007199254740993],"b":[9007199254740995],"nBits":[1]})";
    assert(MultGridDD_LL(path).get_dx()[0] == dd_128(1));
    assert(MultGridQ_LL(path).get_dx()[0] == float128(1));
    for (const char* invalid : {
            R"({"a":["nonsense"],"b":[1],"nBits":[3]})",
            R"({"a":[0],"b":["1e2junk"],"nBits":[3]})",
            R"({"a":[0,1],"b":[1,2],"nBits":[3]})",
            R"({"a":[0],"b":[1],"nBits":[3,4]})",
            R"({"a":0,"b":[1],"nBits":[3]})"}) {
        std::ofstream(path) << invalid;
        expect_invalid_json<MultGridD_LL>(path);
        expect_invalid_json<MultGridDD_LL>(path);
        expect_invalid_json<MultGridQ_LL>(path);
    }
}

int main() {
    test_multigrid_json_fields();
    test_multigrid<double, long long>();
    test_multigrid<double, util::i128>();
    test_multigrid<float128, long long>();
    test_multigrid<float128, util::i128>();
    test_multigrid<dd_128, long long>();
    test_multigrid<dd_128, util::i128>();

    test_save_load_roundtrip_multigrid<double, long long>();
    test_save_load_roundtrip_multigrid<double, util::i128>();
    test_save_load_roundtrip_multigrid<float128, long long>();
    test_save_load_roundtrip_multigrid<float128, util::i128>();
    test_save_load_roundtrip_multigrid<dd_128, long long>();
    test_save_load_roundtrip_multigrid<dd_128, util::i128>();

    test_dd128_exact_save_load_roundtrip_multigrid<long long>();
    test_dd128_exact_save_load_roundtrip_multigrid<util::i128>();

    test_multigrid_roundtrip();

    std::cout << "\n=== All MultQTGrid tests PASSED ===\n";
    return 0;
}
