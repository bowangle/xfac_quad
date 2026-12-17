#include <xfac_quad_runner/xf-qd-runner.hpp>

#include <algorithm>
#include <cassert>
#include <filesystem>

using namespace xfac_quad_runner;
using Scalar = std::complex<double>;
using Id = std::vector<int>;
using Runner1D = TCI2_1D_Runner<Scalar, util::i128>;
using RunnerND = TTCI_runner<Scalar, util::i128>;

// The two indices 2^74 and 2^74 + 1 have the same double coordinate.
constexpr int bits = 75;

void check_samples(auto& runner, const Id& first, const Id& next, CacheLevel cache)
{
    assert(runner.function_id(first) == Scalar(1));
    assert(runner.function_id(next) == Scalar(2));
    assert(runner.function_id(first) == Scalar(1));
    const int hits = cache == CacheLevel::runner ? 1 : 0;
    assert(runner.counter == 3 - hits);
    assert(runner.counter_cached == hits);
}

// A rank-one train that distinguishes adjacent IDs even when double cannot.
template <class Sint>
std::vector<Sint> error_samples(int width, int count)
{
    qtgrid::QTGrid<double, Sint> grid(0, 1000, width);
    xfac_quad::TensorTrain<Scalar> tt;
    for (int i = 0; i < width; ++i) {
        auto& core = tt.M.emplace_back(1, 2, 1);
        core(0, 0, 0) = 1;
        core(0, 1, 0) = i == 0 ? 2 : 1;
    }

    std::vector<Sint> indices;
    const auto report = error_TT_on_grid_point<double, Sint>(tt, [&](const Id& id) {
        indices.push_back(grid.id_to_index(id));
        return Scalar(1 + id[0]);
    }, grid, count);
    assert(indices.size() == static_cast<std::size_t>(count));
    assert(report.l_ref == report.l_tt);
    for (int i = 0; i < count; ++i)
        assert(report.l_point[i] == grid.index_to_coord(indices[i]));
    return indices;
}

int main()
{
    assert(error_samples<long long>(2, 1) == std::vector<long long>{0});
    assert(error_samples<long long>(2, 5) == std::vector<long long>({0, 1, 2, 2, 3}));

    // The old floating-point linspace overshot 1000 at the last sample.
    const auto samples = error_samples<util::i128>(bits, 1000);
    assert(samples.front() == 0 && samples.back() == (util::i128(1) << bits) - 1);
    assert(std::count_if(samples.begin(), samples.end(), [](auto k) { return k & 1; }) == 500);

    // Multiplying the last index by the sample number before dividing would overflow.
    const auto last = (util::i128(1) << 126) - 1;
    assert(error_samples<util::i128>(126, 4) ==
           std::vector<util::i128>({0, last / 3, 2 * (last / 3), last}));

    qtgrid::QTGrid<double, util::i128> grid(0, 1e6, bits);
    qtgrid::MultQTGrid<double, util::i128> mgrid({0, 0}, {1e6, 1e6}, {bits, bits});
    const auto tree = xfac_quad::makeTuckerTree(2, bits);
    Id first(bits, 0);
    first[bits - 1] = 1;
    Id next = first;
    next[0] = 1;
    Id pair(2 * bits, 0);
    pair[2 * bits - 1] = 1;
    Id next_pair = pair;
    next_pair[bits] = 1; // Low bit of the second axis, not the first.
    assert(grid.id_to_coord(first) == grid.id_to_coord(next));
    assert(mgrid.id_to_coord(pair) == mgrid.id_to_coord(next_pair));

    for (auto cache : {CacheLevel::none, CacheLevel::runner, CacheLevel::xfac}) {
        TCI2_1D_runner_param<Scalar> p(bits, 2, 4, {.pivot1 = first, .cache = cache});
        ttci_runner_param<Scalar> mp(2, 4, {.pivot1 = pair, .cache = cache});
        auto one = Runner1D::from_id(grid, p, [](const Id& id) { return Scalar(1 + id[0]); });
        auto two = RunnerND::from_id(mgrid, tree, mp, [](const Id& id) { return Scalar(1 + id[bits]); });
        check_samples(one, first, next, cache);
        check_samples(two, pair, next_pair, cache);

        // The original constructors still accept coordinate callbacks.
        Runner1D coord(grid, p, [](double x) { return Scalar(x); });
        RunnerND coords(mgrid, tree, mp, [](const auto& x) { return Scalar(x[1]); });
        assert(coord.function_id(next) == Scalar(5e5));
        assert(coords.function_id(next_pair) == Scalar(5e5));

        if (cache != CacheLevel::xfac) continue;
        // Metadata needs the upper endpoint, which has no ID on a half-open grid.
        try {
            one.fit({}, false, false, "runner_id_1d", 4, {0.5});
            assert(false);
        } catch (const std::invalid_argument&) {}

        one.fit({}, false, false, "runner_id_1d", 4);
        xfac_quad::TensorTrain<Scalar> tt;
        tt.M = xfac_quad::load_vector_tensor<Scalar>("runner_id_1d.tt");
        assert(std::abs(tt.eval(first) - Scalar(1)) < 1e-12);
        assert(std::abs(tt.eval(next) - Scalar(2)) < 1e-12);
        std::filesystem::remove("runner_id_1d.tt");

        two.fit({}, false, false, "runner_id_2d", 4);
        auto fitted = xfac_quad::TensorTree<Scalar>::load("runner_id_2d.tt");
        assert(std::abs(fitted.eval(pair) - Scalar(1)) < 1e-12);
        assert(std::abs(fitted.eval(next_pair) - Scalar(2)) < 1e-12);
        std::filesystem::remove("runner_id_2d.tt");
    }
}
