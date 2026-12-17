#include <cassert>
#include <cfenv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>
#include "type_double_double.h"
#include <QTgrid-quad/grid.h>
#include "type_int128.h"
#include "type_float128_boost.h"
#include <QTgrid-quad/grid_alias.h>

using namespace qtgrid;

template <typename Grid>
void test_one_grid_roudtrip(const char* name, const int nBit) {
    std::cout << "[TEST] " << name << " nBit=" << nBit << "\n";

    using Scalar = typename Grid::scalar_type;

    Grid g(-5, 10, nBit);

    Scalar x = Scalar(1.25);

    std::cout << std::scientific << std::setprecision(std::numeric_limits<Scalar>::max_digits10) << "a=" << g.get_a() <<"\n";
    std::cout << "b="<< g.get_b() <<"\n";
    std::cout << "N="<< g.get_N() <<"\n";
    std::cout << "nBits="<< g.get_nBits() <<"\n";

    auto bits = g.coord_to_id(x);
    Scalar x2 = g.id_to_coord(bits);
    // x2 is x mapped on grid

    auto bits_2 = g.coord_to_id(x2);
    Scalar x3 = g.id_to_coord(bits_2);

    std::cout << std::scientific << std::setprecision(std::numeric_limits<Scalar>::max_digits10)
        <<"x = " << x <<"; x2 = " << x2 << " -> x3 = " << x3 << "\n";

    if constexpr (std::is_same_v<Scalar, double>) {
        assert(std::abs(double(x2 - x3)) < 1e-12);
    }
}

template <typename Scalar, typename Sint>
void test_index_rounding() {
    constexpr int n = std::numeric_limits<Scalar>::digits;
    QTGrid<Scalar, Sint> grid(0, 1, n);
    MultQTGrid<Scalar, Sint> multigrid({0}, {1}, {n});

    // k = 2^(n-1) + 1 is exact, but adding 0.5 can round it to k + 1.
    std::vector<int> bits(n, 0);
    bits.front() = bits.back() = 1;
    assert(grid.coord_to_id(grid.id_to_coord(bits)) == bits);
    assert(multigrid.coord_to_id(multigrid.id_to_coord(bits)) == bits);

    // A positive half-step rounds to 1; a negative one rounds out of range.
    bits.back() = 0;
    const Scalar half_step = grid.get_dx() / Scalar(2);
    assert(grid.coord_to_id(half_step) == bits);
    try {
        grid.coord_to_id(-half_step);
        assert(false && "negative half-step should round to -1");
    } catch (const std::out_of_range&) {}
}

template <typename Exception, typename F>
void expect_throw(F f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    assert(false && "expected an exception");
}

template <typename Scalar>
void test_reference_roundtrip(int n) {
    using I = util::i128;
    const I center = I(1) << (n - 1);
    const QTGrid<Scalar, I> grid(-1, 1, n, center, 0);
    auto bits = [&](I k) { return grid.index_to_id(k); };

    // These neighbors are distinct around zero, but lost if we subtract a.
    for (int delta = -3; delta <= 3; ++delta) {
        const I k = center + delta;
        const auto id = grid.index_to_id(k);
        const Scalar x = grid.index_to_coord(k);
        assert(grid.id_to_index(id) == k);
        assert(x == Scalar(delta) * grid.get_dx());
        assert(grid.coord_to_index(x) == k);
        assert(grid.id_to_coord(id) == x);
        assert(grid.coord_to_id(x) == id);
    }
    const Scalar half = grid.get_dx() / Scalar(2);
    assert(grid.coord_to_id(-half) == bits(center));
    assert(grid.coord_to_id(half) == bits(center + 1));
    assert(grid.coord_to_id(-Scalar(3) * half) == bits(center - 1));
    assert(grid.coord_to_id(grid.get_a()) == bits(0));
    assert(grid.coord_to_id(grid.get_b()) == bits(grid.get_N() - 1));

    // Inferring a reference on a symmetric grid must not lose the low bit.
    const QTGrid<Scalar, I> inferred(-1, 1, n, center + 1);
    assert(inferred.get_x_ref() == grid.get_dx());
    assert(inferred.coord_to_id(Scalar(0)) == bits(center));

    // The offset itself need not be representable in Scalar.
    const QTGrid<Scalar, I> shifted(-1, 1, n, center + 1, grid.get_dx());
    assert(shifted.coord_to_id(Scalar(0)) == bits(center));
    assert(shifted.coord_to_id(shifted.get_x_ref()) == bits(center + 1));
}

void test_reference_overflow() {
    using I = util::i128;
    const QTGrid<double, I> high(-1, 1, 3, (std::numeric_limits<I>::max)(), 0);
    const QTGrid<double, I> low(-1, 1, 3, (std::numeric_limits<I>::lowest)(), 0);
    expect_throw<std::overflow_error>([&] { high.coord_to_id(0.25); });
    expect_throw<std::overflow_error>([&] { low.coord_to_id(-0.25); });
    expect_throw<std::overflow_error>([&] { low.id_to_coord({0, 0, 0}); });
}

void test_index_conversions() {
    const QTGrid<double, long long> grid(0, 8, 3);
    assert(grid.index_to_id(3) == std::vector<int>({1, 1, 0}));
    assert(grid.id_to_index({1, 1, 0}) == 3);
    assert(grid.coord_to_index(2.5) == 3);
    assert(grid.coord_to_index(8) == 7);
    for (long long k : {-1, 8}) {
        expect_throw<std::out_of_range>([&] { grid.index_to_id(k); });
        expect_throw<std::out_of_range>([&] { grid.index_to_coord(k); });
    }

    const MultQTGrid<double, long long> multi({0, 0}, {2, 4}, {1, 2});
    expect_throw<std::invalid_argument>([&] { multi.index_to_id({0}); });
    expect_throw<std::invalid_argument>([&] { multi.index_to_coord({0, 1, 2}); });
    expect_throw<std::invalid_argument>([&] { multi.coord_to_index({}); });
    expect_throw<std::out_of_range>([&] { multi.index_to_id({0, 4}); });
    expect_throw<std::out_of_range>([&] { multi.index_to_coord({-1, 0}); });

    // Integer-only conversions remain exact even when coordinates alias.
    using I = util::i128;
    const I last = (I(1) << 126) - 1;
    const QTGrid<double, I> widest(0, 1, 126);
    assert(widest.index_to_id(last) == std::vector<int>(126, 1));
    assert(widest.id_to_index(std::vector<int>(126, 1)) == last);
    const MultQTGrid<double, I> wide({0, 0}, {1, 1}, {126, 75});
    const std::vector<I> indices{last, (I(1) << 74) + 1};
    const auto id = wide.index_to_id(indices);
    assert(id.size() == 201 && wide.id_to_index(id) == indices);
}

void test_axis_validation() {
    using Multi = MultQTGrid<double, long long>;
    for (int bits : {-1, 63}) {
        expect_throw<std::invalid_argument>([&] { GridD_LL bad(0, 1, bits); });
        expect_throw<std::invalid_argument>([&] { Multi bad({0, 0}, {1, 1}, {3, bits}); });
    }
    expect_throw<std::invalid_argument>([] { Multi bad({0, 1}, {1, 1}, {3, 3}); });
    expect_throw<std::invalid_argument>([] { Multi bad({0}, {1, 2}, {3}); });
    const Multi grid({0}, {1}, {3});
    expect_throw<std::out_of_range>([&] { grid.get_axis(1); });

    GridD_LL single(-1, 1, 3, 4);
    const auto& axis = single.get_axis();
    single.update_padding_1l_bit();
    assert(axis.N == 16 && axis.k_offset == 8 && axis.dx == 0.125);
    assert(axis.index_to_coord(9) == 0.125 && axis.coord_to_index(0.125) == 9);
    single.update_padding_1h_bit();
    assert(axis.N == 32 && axis.b == 3 && axis.coord_to_index(0.125) == 9);
}

void test_bit_validation() {
    const QTGrid<double, long long> grid(0, 8, 3);
    const MultQTGrid<double, util::i128> multi({0, 0}, {2, 4}, {1, 2});
    const std::vector<std::vector<int>> invalid = {
        {}, {1, 0}, {1, 0, 1, 0}, {-1, 0, 1}, {1, 0, 2}
    };
    for (const auto& bits : invalid) {
        expect_throw<std::invalid_argument>([&] { grid.id_to_coord(bits); });
        expect_throw<std::invalid_argument>([&] { multi.id_to_coord(bits); });
        expect_throw<std::invalid_argument>([&] { grid.id_to_index(bits); });
        expect_throw<std::invalid_argument>([&] { multi.id_to_index(bits); });
    }

    assert(grid.id_to_coord({1, 0, 1}) == 5);
    assert(multi.id_to_coord({1, 0, 1}) == std::vector<double>({1, 2}));

    // A zero-bit axis has one point and consumes no bits.
    const QTGrid<double, long long> single(3, 4, 0);
    const MultQTGrid<double, long long> mixed({3, 0}, {4, 2}, {0, 1});
    assert(single.index_to_id(0).empty() && single.id_to_index({}) == 0);
    assert(single.id_to_coord({}) == 3);
    assert(mixed.id_to_coord({1}) == std::vector<double>({3, 1}));
}

template <typename Scalar>
void test_inferred_reference() {
    using Grid = QTGrid<Scalar, long long>;
    const Grid centered(-1, 1, 3, 4);
    assert(centered.get_x_ref() == Scalar(0));
    assert(centered.id_to_coord({0, 0, 0}) == Scalar(-1));
    assert(centered.coord_to_id(Scalar(0)) == std::vector<int>({0, 0, 1}));

    const Grid shifted(2, 6, 3, 3);
    assert(shifted.get_x_ref() == Scalar(3.5));
    assert(shifted.id_to_coord({0, 0, 0}) == Scalar(2));
    assert(shifted.coord_to_id(Scalar(3.5)) == std::vector<int>({1, 1, 0}));
}

template <typename Scalar, typename Sint>
void test_low_bit_padding() {
    for (int offset : {0, 3, 4}) {
        QTGrid<Scalar, Sint> grid(-1, 1, 3, offset, Scalar(-1 + offset * 0.25));
        for (int pass = 0; pass < 2; ++pass) {
            const auto before = grid;
            grid.update_padding_1l_bit();
            assert(grid.get_nBits() == before.get_nBits() + 1);
            assert(grid.get_N() == 2 * before.get_N());
            assert(grid.get_dx() == before.get_dx() / Scalar(2));
            assert(grid.get_x_ref() == before.get_x_ref());
            assert(grid.get_k_offset() == 2 * before.get_k_offset());
            for (int k = 0; k < before.get_N(); ++k) {
                std::vector<int> bits(before.get_nBits());
                for (int i = 0; i < before.get_nBits(); ++i)
                    bits[i] = (k >> i) & 1;
                const Scalar x = before.id_to_coord(bits);
                bits.insert(bits.begin(), 0); // LSB first: k becomes 2*k.
                assert(grid.id_to_coord(bits) == x);
                assert(grid.coord_to_id(x) == bits);
            }
        }
    }

    for (Sint offset : {(std::numeric_limits<Sint>::max)(),
                        (std::numeric_limits<Sint>::lowest)() / 2}) {
        QTGrid<Scalar, Sint> grid(-1, 1, 3, offset, 0);
        expect_throw<std::overflow_error>([&] { grid.update_padding_1l_bit(); });
        assert(grid.get_k_offset() == offset && grid.get_N() == 8);
        assert(grid.get_nBits() == 3 && grid.get_dx() == Scalar(0.25));
    }
}

template <typename Scalar>
void test_spacing_and_padding_limits() {
    using Grid = QTGrid<Scalar, long long>;
    using Multi = MultQTGrid<Scalar, long long>;
    using std::ldexp;
    const Scalar tiny = std::numeric_limits<Scalar>::denorm_min();
    expect_throw<std::underflow_error>([&] { Grid bad(0, tiny, 1); });
    expect_throw<std::underflow_error>([&] { Multi bad({0}, {tiny}, {1}); });

    // Positive subnormal steps are allowed, but halving the smallest is not.
    const Scalar width = ldexp(tiny, 1);
    Grid fine(0, width, 1, 1, tiny);
    expect_throw<std::underflow_error>([&] { fine.update_padding_1l_bit(); });
    assert(fine.get_dx() == tiny && fine.get_k_offset() == 1);
    assert(fine.get_nBits() == 1 && fine.get_N() == 2);

    // The new endpoint may overflow, or be finite while the new span overflows.
    const Scalar large = ldexp(Scalar(1), std::numeric_limits<Scalar>::max_exponent - 1);
    for (Grid grid : {Grid(0, large, 2), Grid(-large, 0, 2)}) {
        const auto before = grid;
        expect_throw<std::overflow_error>([&] { grid.update_padding_1h_bit(); });
        assert(grid.get_b() == before.get_b() && grid.get_dx() == before.get_dx());
        assert(grid.get_nBits() == 2 && grid.get_N() == 4);
    }
    Grid normal(-1, 1, 3, 4, 0);
    normal.update_padding_1h_bit();
    assert(normal.get_b() == Scalar(3) && normal.get_dx() == Scalar(0.25));
    assert(normal.get_N() == 16 && normal.get_k_offset() == 4);
}

template <typename Scalar>
void test_volume_limits() {
    using Multi = MultQTGrid<Scalar, long long>;
    using std::ldexp;
    constexpr int exponent = std::numeric_limits<Scalar>::max_exponent * 3 / 4;
    const Scalar big = ldexp(Scalar(1), exponent);
    const Scalar small = ldexp(Scalar(1), -exponent);
    expect_throw<std::overflow_error>([&] { Multi bad({0, 0}, {big, big}, {0, 0}); });
    expect_throw<std::underflow_error>([&] { Multi bad({0, 0}, {small, small}, {0, 0}); });

    // Neither partial product fits, but the complete product does.
    for (const auto& widths : {std::vector<Scalar>{big, big, small, small},
                               std::vector<Scalar>{small, small, big, big}}) {
        Multi grid({0, 0, 0, 0}, widths, {1, 1, 1, 1});
        assert(grid.delta_volume() == Scalar(0.0625));
    }
    const Scalar tiny = std::numeric_limits<Scalar>::denorm_min();
    Multi subnormal({0}, {tiny}, {0});
    assert(subnormal.delta_volume() == tiny);
}

template <typename Scalar, typename Sint>
void test_coordinate_bounds() {
    // Multiplying the midpoint by N before dividing overflows a double.
    QTGrid<Scalar, Sint> large(0, 1e308, 8);
    MultQTGrid<Scalar, Sint> multi({0, 0}, {1, 1e308}, {1, 8});
    std::vector<int> midpoint(8, 0);
    midpoint.back() = 1;
    assert(large.coord_to_id(Scalar(5e307)) == midpoint);
    midpoint.insert(midpoint.begin(), 0);
    assert(multi.coord_to_id({0, 5e307}) == midpoint);
    assert(large.coord_to_id(large.get_b()) == std::vector<int>(8, 1));
    assert(multi.coord_to_id({1, 1e308}) == std::vector<int>(9, 1));

    QTGrid<Scalar, Sint> unit(0, 1, 8);
    const Scalar quarter_step = unit.get_dx() / Scalar(4);
    assert(unit.coord_to_id(-quarter_step) == std::vector<int>(8, 0));
    assert(unit.coord_to_id(Scalar(1) + quarter_step) == std::vector<int>(8, 1));
    for (double x : {-1e300, 1e300}) {
        expect_throw<std::out_of_range>([&] { unit.coord_to_id(Scalar(x)); });
        expect_throw<std::out_of_range>([&] { multi.coord_to_id({x, 0}); });
    }
    const double inf = std::numeric_limits<double>::infinity();
    for (double x : {-inf, inf, std::numeric_limits<double>::quiet_NaN()}) {
        expect_throw<std::invalid_argument>([&] { unit.coord_to_id(Scalar(x)); });
        expect_throw<std::invalid_argument>([&] { multi.coord_to_id({0, x}); });
    }
}

void test_grid_roundtrip(){
    test_one_grid_roudtrip<GridD_LL>("GridD_LL", 8);
    test_one_grid_roudtrip<GridD_QI>("GridD_QI", 8);
    test_one_grid_roudtrip<GridQ_LL>("GridQ_LL", 8);
    test_one_grid_roudtrip<GridQ_QI>("GridQ_QI", 8);
    test_one_grid_roudtrip<GridDD_LL>("GridDD_LL", 8);
    test_one_grid_roudtrip<GridDD_QI>("GridDD_QI", 8);

    test_one_grid_roudtrip<GridD_LL>("GridD_LL", 30);
    test_one_grid_roudtrip<GridD_QI>("GridD_QI", 30);
    test_one_grid_roudtrip<GridQ_LL>("GridQ_LL", 30);
    test_one_grid_roudtrip<GridQ_QI>("GridQ_QI", 30);
    test_one_grid_roudtrip<GridDD_LL>("GridDD_LL", 30);
    test_one_grid_roudtrip<GridDD_QI>("GridDD_QI", 30);

    test_one_grid_roudtrip<GridD_LL>("GridD_LL", 40);
    test_one_grid_roudtrip<GridD_QI>("GridD_QI", 40);
    test_one_grid_roudtrip<GridQ_LL>("GridQ_LL", 40);
    test_one_grid_roudtrip<GridQ_QI>("GridQ_QI", 40);
    test_one_grid_roudtrip<GridDD_LL>("GridDD_LL", 40);
    test_one_grid_roudtrip<GridDD_QI>("GridDD_QI", 40);

    test_one_grid_roudtrip<GridD_LL>("GridD_LL", 48);
    test_one_grid_roudtrip<GridD_QI>("GridD_QI", 48);
    test_one_grid_roudtrip<GridQ_LL>("GridQ_LL", 48);
    test_one_grid_roudtrip<GridQ_QI>("GridQ_QI", 48);
    test_one_grid_roudtrip<GridDD_LL>("GridDD_LL", 48);
    test_one_grid_roudtrip<GridDD_QI>("GridDD_QI", 48);

    test_one_grid_roudtrip<GridD_LL>("GridD_LL", 53);
    test_one_grid_roudtrip<GridD_QI>("GridD_QI", 53);
    test_one_grid_roudtrip<GridQ_LL>("GridQ_LL", 53);
    test_one_grid_roudtrip<GridQ_QI>("GridQ_QI", 53);
    test_one_grid_roudtrip<GridDD_LL>("GridDD_LL", 53);
    test_one_grid_roudtrip<GridDD_QI>("GridDD_QI", 53);

    test_one_grid_roudtrip<GridQ_QI>("GridQ_QI", 63);
    test_one_grid_roudtrip<GridDD_QI>("GridDD_QI", 63);

    test_one_grid_roudtrip<GridQ_QI>("GridQ_QI", 100);
    test_one_grid_roudtrip<GridDD_QI>("GridDD_QI", 100);
}

template <typename Scalar, typename Sint>
void testgrid(){
    Scalar a_1 = Scalar(-5.);
    Scalar b_1 = Scalar(10);
    Sint nBit_1 = Sint(15);

    QTGrid<Scalar, Sint> grid (a_1, b_1, nBit_1);
}

template <typename Scalar, typename Sint>
void test_save_load_roundtrip()
{
    Scalar a_1 = Scalar(-5.0);
    Scalar b_1 = Scalar(10.0);
    Sint nBit_1 = Sint(15);

    QTGrid<Scalar, Sint> grid(a_1, b_1, nBit_1);

    // ---------------- SAVE ----------------
    std::string filename = "grid_test";
    grid.save_json(filename);

    // ---------------- LOAD ----------------
    QTGrid<Scalar, Sint> grid2(filename + "_grid_E.json");

    // ---------------- CHECKS ----------------

    auto almost_equal = [](Scalar x, Scalar y) {
        using std::abs;
        using boost::multiprecision::abs;
        return abs(x - y) < Scalar(1e-12);
    };

    std::cout << "a: " << grid.get_a() << " vs " << grid2.get_a() << "\n";
    std::cout << "b: " << grid.get_b() << " vs " << grid2.get_b() << "\n";
    std::cout << "nBits: " << grid.get_nBits() << " vs " << grid2.get_nBits() << "\n";
    std::cout << "k_offset: " << grid.get_k_offset() << " vs " << grid2.get_k_offset() << "\n";
    std::cout << "x_ref: " << grid.get_x_ref() << " vs " << grid2.get_x_ref() << "\n";

    assert(almost_equal(grid.get_a(), grid2.get_a()));
    assert(almost_equal(grid.get_b(), grid2.get_b()));
    assert(grid.get_nBits() == grid2.get_nBits());
    assert(grid.get_k_offset() == grid2.get_k_offset());
    assert(almost_equal(grid.get_x_ref(), grid2.get_x_ref()));

    // derived consistency
    assert(grid2.get_N() == (Sint(1) << grid2.get_nBits()));

    Scalar dx1 = (grid.get_b() - grid.get_a()) / Scalar(grid.get_N());
    Scalar dx2 = (grid2.get_b() - grid2.get_a()) / Scalar(grid2.get_N());

    assert(almost_equal(dx1, dx2));

    std::cout << "QTGrid roundtrip test PASSED\n";
}

template <typename Scalar>
void test_reference_json_roundtrip() {
    using I = util::i128;
    using Grid = QTGrid<Scalar, I>;
    const I center = I(1) << 122;
    const Scalar radius = pi<Scalar>();
    const Scalar reference = radius / Scalar(center);
    const Grid original(-radius, radius, 123, center + 1, reference);
    const std::string base = "grid_reference_test";
    original.save_json(base);

    for (const char* suffix : {"_grid.json", "_grid_E.json"}) {
        const Grid loaded(base + suffix);
        assert(loaded.get_k_offset() == center + 1);
        assert(loaded.get_x_ref() == reference);
        assert(loaded.get_a() == original.get_a());
        assert(loaded.get_b() == original.get_b());
        assert(loaded.get_dx() == original.get_dx());
        assert(loaded.coord_to_id(reference) == original.coord_to_id(reference));
        std::vector<int> bits(123, 0);
        bits.front() = bits.back() = 1;
        assert(loaded.id_to_coord(bits) == reference);
    }
}

template <typename Scalar>
void check_loaded_spacing(const std::string& path) {
    const QTGrid<Scalar, util::i128> grid(path);
    assert(grid.get_nBits() == 10);
    assert(grid.get_dx() == (grid.get_b() - grid.get_a()) / Scalar(1024));
    assert(grid.delta_volume() == grid.get_dx());
}

template <typename Scalar>
void test_cross_precision_json() {
    // The writer's rounded step need not match subtraction in the reader's precision.
    const std::string base = "grid_cross_precision";
    QTGrid<Scalar, long long>(Scalar(0.1), Scalar(1), 10).save_json(base);
    for (const char* suffix : {"_grid.json", "_grid_E.json"}) {
        check_loaded_spacing<double>(base + suffix);
        check_loaded_spacing<dd_128>(base + suffix);
        check_loaded_spacing<float128>(base + suffix);
    }
}

template <typename Scalar>
void test_padded_json_roundtrip() {
    using Grid = QTGrid<Scalar, long long>;
    const std::string base = "grid_padded_test";
    for (int upper : {3, 7}) {
        Grid grid(Scalar(1) / Scalar(10), Scalar(upper) / Scalar(10), 3, 2);
        const Scalar step = grid.get_dx();
        grid.update_padding_1h_bit();
        assert(grid.get_dx() == step);
        grid.save_json(base);
        for (const char* suffix : {"_grid.json", "_grid_E.json"}) {
            Grid loaded(base + suffix);
            // High-bit padding may round b. Reload uses the stored bounds.
            const Scalar expected_step = (grid.get_b() - grid.get_a()) / Scalar(16);
            assert(loaded.get_dx() == expected_step);
            assert(loaded.get_k_offset() == grid.get_k_offset());
            assert(loaded.get_x_ref() == grid.get_x_ref());
            for (int k = 0; k < 16; ++k) {
                std::vector<int> bits(4);
                for (int i = 0; i < 4; ++i) bits[i] = (k >> i) & 1;
                assert(loaded.id_to_coord(bits) == grid.get_x_ref() + Scalar(k - 2) * expected_step);
            }
            loaded.update_padding_1l_bit();
            assert(loaded.get_dx() == expected_step / Scalar(2));
        }
    }
}

void test_repeated_padding_json() {
    // The upper endpoint crosses a power of two, where the double ULP changes.
    GridD_LL grid(1.0 - 9 * 0x1p-53, 1.0, 1);
    const double step = grid.get_dx();
    for (int i = 0; i < 10; ++i) grid.update_padding_1h_bit();
    assert(grid.get_b() == grid.get_a() + std::ldexp(step, grid.get_nBits()));
    grid.save_json("grid_repeated_padding");
    GridD_LL loaded("grid_repeated_padding_grid_E.json");
    assert(loaded.get_a() == grid.get_a() && loaded.get_b() == grid.get_b());
    assert(loaded.get_dx() == std::ldexp(grid.get_b() - grid.get_a(), -grid.get_nBits()));
}

void test_json_bit_width() {
    const std::string path = "grid_bad_width.json";
    for (const json& invalid : json::array({-1, 63, 3.75, 1e100, 4294967304ULL,
                                           18446744073709551615ULL, "3", true, nullptr})) {
        std::ofstream(path) << json{{"a", 0}, {"b", 1}, {"nBits", invalid}};
        expect_throw<std::runtime_error>([&] { GridD_LL bad(path); });
        std::ofstream(path) << json{{"a", {0}}, {"b", {1}}, {"nBits", {invalid}}};
        expect_throw<std::runtime_error>([&] { MultQTGrid<double, long long> bad(path); });
    }
}

void test_reference_json_compatibility() {
    const std::string path = "grid_legacy_test.json";
    json j = {{"a", -2}, {"b", 2}, {"nBits", 3}};
    std::ofstream(path) << j;
    const GridD_LL legacy(path);
    assert(legacy.get_k_offset() == 0 && legacy.get_x_ref() == -2);

    j["x_ref"] = "0";
    for (const char* invalid : {"", "4junk", "9223372036854775808"}) {
        j["k_offset"] = invalid;
        std::ofstream(path) << j;
        expect_throw<std::runtime_error>([&] { GridD_LL bad(path); });
    }
    j["k_offset"] = "4";
    std::ofstream(path) << j;
    const GridD_LL old_reference(path);
    assert(old_reference.get_dx() == 0.5 && old_reference.get_k_offset() == 4);
    // A stale saved step must neither override the bounds nor prevent loading.
    j["dx"] = "1";
    std::ofstream(path) << j;
    assert(GridD_LL(path).get_dx() == 0.5);
    j.erase("dx");
    j["x_ref"] = "0junk";
    std::ofstream(path) << j;
    expect_throw<std::runtime_error>([&] { GridD_LL bad(path); });
}

template <typename Sint>
void test_dd128_exact_save_load_roundtrip()
{
    const dd_128 pi_value = pi<dd_128>();
    const dd_128 a = pi_value / dd_128(8);
    const dd_128 b = pi_value / dd_128(4);
    constexpr int nBits = 15;

    QTGrid<dd_128, Sint> original(a, b, nBits);
    const std::string filename = "grid_dd128_exact_test";
    original.save_json(filename);

    // Both compatibility files carry the exact dd_128 representation.
    QTGrid<dd_128, Sint> loaded(filename + "_grid.json");
    QTGrid<dd_128, Sint> loaded_E(filename + "_grid_E.json");

    auto check_exact = [&](const QTGrid<dd_128, Sint>& candidate) {
        assert(candidate.get_a() == original.get_a());
        assert(candidate.get_b() == original.get_b());
        assert(candidate.get_nBits() == original.get_nBits());
        assert(candidate.get_N() == original.get_N());
        assert(candidate.get_dx() == original.get_dx());
        assert(candidate.get_k_offset() == original.get_k_offset());
        assert(candidate.get_x_ref() == original.get_x_ref());
    };

    check_exact(loaded);
    check_exact(loaded_E);

    // Explicitly verify that these values exercise the low component.
    assert(a.x[1] != 0.0);
    assert(b.x[1] != 0.0);

    std::cout << "QTGrid dd_128 exact hi/lo roundtrip test PASSED\n";
}

int main() {
    QTGrid<double, long long> extreme(1e308, 1.5e308, 8);
    std::feclearexcept(FE_OVERFLOW);
    expect_throw<std::out_of_range>([&] { extreme.coord_to_id(-1e308); });
    assert(!std::fetestexcept(FE_OVERFLOW));

    test_reference_roundtrip<double>(75);
    test_reference_roundtrip<double>(126);
    test_reference_roundtrip<float128>(123);
    test_reference_roundtrip<dd_128>(123);
    test_reference_overflow();
    test_index_conversions();
    test_axis_validation();
    test_bit_validation();
    test_inferred_reference<double>();
    test_inferred_reference<float128>();
    test_inferred_reference<dd_128>();
    test_low_bit_padding<double, long long>();
    test_low_bit_padding<float128, util::i128>();
    test_low_bit_padding<dd_128, util::i128>();

    test_spacing_and_padding_limits<double>();
    test_spacing_and_padding_limits<float128>();
    test_spacing_and_padding_limits<dd_128>();
    test_volume_limits<double>();
    test_volume_limits<float128>();
    test_volume_limits<dd_128>();

    test_coordinate_bounds<double, long long>();
    test_coordinate_bounds<float128, util::i128>();
    test_coordinate_bounds<dd_128, util::i128>();

    test_index_rounding<double, long long>();
    test_index_rounding<float128, util::i128>();
    test_index_rounding<dd_128, util::i128>();

    testgrid<double, long long>();
    testgrid<double, util::i128>();
    testgrid<float128, long long>();
    testgrid<float128, util::i128>();
    testgrid<dd_128, long long>();
    testgrid<dd_128, util::i128>();

    test_save_load_roundtrip<double, long long>();
    test_save_load_roundtrip<double, util::i128>();
    test_save_load_roundtrip<float128, long long>();
    test_save_load_roundtrip<float128, util::i128>();
    test_save_load_roundtrip<dd_128, long long>();
    test_save_load_roundtrip<dd_128, util::i128>();

    test_reference_json_roundtrip<double>();
    test_reference_json_roundtrip<float128>();
    test_reference_json_roundtrip<dd_128>();
    test_cross_precision_json<double>();
    test_cross_precision_json<dd_128>();
    test_cross_precision_json<float128>();
    test_padded_json_roundtrip<double>();
    test_padded_json_roundtrip<float128>();
    test_padded_json_roundtrip<dd_128>();
    test_repeated_padding_json();
    test_json_bit_width();
    test_reference_json_compatibility();
    test_dd128_exact_save_load_roundtrip<long long>();
    test_dd128_exact_save_load_roundtrip<util::i128>();

    test_grid_roundtrip();
}
