#include <xfac_quad_runner/xf-qd-runner.hpp>

#include <algorithm>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <utility>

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

template<class Error, class F>
void expect_throw(F&& call)
{
    try { call(); }
    catch (const Error&) { return; }
    assert(false);
}

// Exercise the same lifecycle for both algorithms, including direct iteration.
template<class Runner>
void check_session(Runner& runner, const std::string& prefix)
{
    auto snapshot = [&] {
        std::ifstream file(prefix + ".tt", std::ios::binary);
        assert(file);
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    expect_throw<std::logic_error>([&] { runner.tci(); });
    expect_throw<std::logic_error>([&] { runner.iterate(); });
    expect_throw<std::logic_error>([&] { runner.finalize(prefix); });
    auto& ci = runner.prepare({}, [](const auto&) { return true; }, false);
    assert(&ci == &std::as_const(runner).tci());
    assert(ci.param.cond);
    const auto start = ci.cIter;
    runner.iterate();
    assert(ci.cIter == start + 1);
    const auto error = runner.finalize(prefix, false, 8);
    assert(error.abs_abs_max < 1e-12);
    assert(&ci == &runner.tci() && ci.cIter == start + 1);
    ci.iterate();
    runner.finalize(prefix, false, 8);
    assert(ci.cIter == start + 2);
    const auto staged = snapshot();
    assert(!staged.empty());
    expect_throw<std::invalid_argument>([&] { runner.finalize(prefix, false, 0); });
    expect_throw<std::invalid_argument>([&] { runner.iterate(-1); });
    expect_throw<std::invalid_argument>([&] {
        runner.prepare({}, [](const auto&) { return false; }, false);
    });
    assert(&ci == &runner.tci());
    expect_throw<std::runtime_error>([&] { runner.finalize(prefix + ".tt/invalid", false, 4); });
    runner.fit({}, false, false, prefix, 8);
    assert(!runner.tci().param.cond && snapshot() == staged);
    runner.tci().param.bondDim = 3;
    runner.iterate(2);
    assert(runner.tci().param.bondDim == 3 && runner.tci().cIter == start + 4);
    std::filesystem::remove(prefix + ".tt");
}

void check_metadata_reuse()
{
    const std::string prefix = "session_metadata";
    const auto path = prefix + "_f_values.json";
    Runner1D runner({0, 1, 4}, {4, 2, 4, {.fullPiv = true}},
                    [](double x) { return Scalar(x < 0.5 ? 2 : 5); });
    runner.prepare({}, {}, false);
    runner.iterate(2);
    runner.finalize(prefix, false, 8, {0.5}, [](double) { return Scalar(2); });
    const auto [endpoint, points, values] = load_fvalues_from_json<Scalar>(path);
    assert(endpoint == Scalar(5) && points == std::vector<double>{0.5});
    assert(values == std::vector<Scalar>{Scalar(2)});
    assert(std::abs(runner.tci().tt.eval(runner.grid.coord_to_id(0.5)) - Scalar(5)) < 1e-12);
    expect_throw<std::invalid_argument>([&] { runner.finalize(prefix, false, 0); });
    assert(std::filesystem::exists(path));
    runner.finalize(prefix, false, 8);
    assert(!std::filesystem::exists(path));
    std::filesystem::remove(prefix + ".tt");
}

void check_sessions()
{
    qtgrid::QTGrid<double, util::i128> line(0, 1, 4);
    qtgrid::MultQTGrid<double, util::i128> plane({0, 0}, {1, 1}, {2, 2});
    auto tree = xfac_quad::makeTuckerTree(2, 2);
    for (auto cache : {CacheLevel::none, CacheLevel::runner, CacheLevel::xfac}) {
        TCI2_1D_runner_param<Scalar> p(4, 2, 4, {.fullPiv = true, .cache = cache});
        ttci_runner_param<Scalar> mp(2, 4, {.fullPiv = true, .cache = cache});
        Runner1D one(line, p, [](double x) { return Scalar(1 + x); });
        auto two = RunnerND::from_id(plane, tree, mp, [](const Id& id) { return Scalar(1 + id[0]); });
        check_session(one, "session_line");
        check_session(two, "session_tree");
        one.tci().makeCanonical();
        assert(std::abs(one.tci().tt.eval({1, 0, 0, 0}) - Scalar(1.0625)) < 1e-12);
        one.prepare({0.25}, {}, false);
        assert(one.tci().param.bondDim == 4);
        two.prepare({{0.25, 0.5}}, {}, false);
        assert(two.tci().param.bondDim == 4);

        // A zero-valued first pivot fails validation before parallel sampling.
        Runner1D bad(line, p, [](double x) { return Scalar(x); });
        expect_throw<std::invalid_argument>([&] { bad.prepare(); });
        expect_throw<std::logic_error>([&] { bad.tci(); });
    }
    for (int n : {0, 1}) {
        expect_throw<std::invalid_argument>([&] {
            Runner1D bad({0, 1, n}, {n, 2, 4}, [](double) { return Scalar(1); });
        });
    }
    expect_throw<std::invalid_argument>([&] {
        RunnerND bad({{0}, {1}, {1}}, xfac_quad::makeTuckerTree(1, 1), {2, 4},
                     [](auto) { return Scalar(1); });
    });
}

int main()
{
    check_sessions();
    check_metadata_reuse();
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
