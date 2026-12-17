// Exact save/load roundtrip tests for TCI2_1D_runner_param and ttci_runner_param.

#include "test_common.hpp"

#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <nlohmann/json.hpp>

using namespace xfac_quad_runner;
using testing::check;

template<typename Real>
bool exactly_equal(const Real& lhs, const Real& rhs)
{
    if constexpr (std::is_same_v<Real, dd_128>) {
        return lhs.x[0] == rhs.x[0] && lhs.x[1] == rhs.x[1];
    } else {
        return lhs == rhs;
    }
}

template<typename Scalar>
void test_roundtrip(const std::string& type_label)
{
    using Real = typename Eigen::NumTraits<Scalar>::Real;

    const Real reltol = Eigen::NumTraits<Real>::epsilon() * Real(100);
    const std::string ctx = "TCI2_1D_runner_param<" + type_label + ">";
    const std::string path =
        "test/xfac_quad_runner/output_param/param_" + type_label + ".json";

    TCI2_1D_runner_opts<Scalar> opts{
        .reltol = reltol,
        .pivot1 = {1, 0, 1, 1, 0, 0, 1},
        .fullPiv = true,
        .nRookIter = 17,
        .cache = CacheLevel::runner
    };
    const TCI2_1D_runner_param<Scalar> saved(7, 123, 45, opts);

    saved.save(path);

    std::ifstream input(path);
    nlohmann::json saved_json;
    input >> saved_json;
    check(!saved_json.contains("pivot1"), ctx, "pivot1 is not saved");

    const TCI2_1D_runner_param<Scalar> loaded(path, saved.pivot1);
    const TCI2_1D_runner_param<Scalar> loaded_without_pivot(path);

    check(saved.nBit == loaded.nBit, ctx, "nBit roundtrips exactly");
    check(saved.nb_iter == loaded.nb_iter, ctx, "nb_iter roundtrips exactly");
    check(saved.bondDim == loaded.bondDim, ctx, "bondDim roundtrips exactly");
    check(exactly_equal(saved.reltol, loaded.reltol), ctx,
          "reltol roundtrips exactly");
    check(saved.pivot1 == loaded.pivot1, ctx,
          "pivot1 can be supplied when loading");
    check(loaded_without_pivot.pivot1.empty(), ctx,
          "pivot1 defaults to empty when loading");
    check(saved.fullPiv == loaded.fullPiv, ctx, "fullPiv roundtrips exactly");
    check(saved.nRookIter == loaded.nRookIter, ctx,
          "nRookIter roundtrips exactly");
    check(saved.cache == loaded.cache, ctx, "cache roundtrips exactly");
    check(saved.useCachedFunction_xfac_lvl ==
              loaded.useCachedFunction_xfac_lvl,
          ctx, "xfac cache flag roundtrips exactly");
    check(saved.do_cache_runner_lvl == loaded.do_cache_runner_lvl,
          ctx, "runner cache flag roundtrips exactly");
}

template<typename Scalar>
void test_ttci_roundtrip(const std::string& type_label)
{
    using Real = typename Eigen::NumTraits<Scalar>::Real;

    const Real reltol = Eigen::NumTraits<Real>::epsilon() * Real(100);
    const std::string ctx = "ttci_runner_param<" + type_label + ">";
    const std::string path =
        "test/xfac_quad_runner/output_param/ttci_param_" + type_label + ".json";

    ttci_runner_opts<Scalar> opts{
        .reltol = reltol,
        .pivot1 = {1, 0, 1, 1, 0, 0, 1},
        .fullPiv = true,
        .nRookIter = 17,
        .cache = CacheLevel::runner
    };
    const ttci_runner_param<Scalar> saved(123, 45, opts);

    saved.save(path);

    std::ifstream input(path);
    nlohmann::json saved_json;
    input >> saved_json;
    check(!saved_json.contains("pivot1"), ctx, "pivot1 is not saved");

    const ttci_runner_param<Scalar> loaded(path, saved.pivot1);
    const ttci_runner_param<Scalar> loaded_without_pivot(path);

    check(saved.nb_iter == loaded.nb_iter, ctx, "nb_iter roundtrips exactly");
    check(saved.bondDim == loaded.bondDim, ctx, "bondDim roundtrips exactly");
    check(exactly_equal(saved.reltol, loaded.reltol), ctx,
          "reltol roundtrips exactly");
    check(saved.pivot1 == loaded.pivot1, ctx,
          "pivot1 can be supplied when loading");
    check(loaded_without_pivot.pivot1.empty(), ctx,
          "pivot1 defaults to empty when loading");
    check(saved.fullPiv == loaded.fullPiv, ctx, "fullPiv roundtrips exactly");
    check(saved.nRookIter == loaded.nRookIter, ctx,
          "nRookIter roundtrips exactly");
    check(saved.cache == loaded.cache, ctx, "cache roundtrips exactly");
    check(saved.useCachedFunction_xfac_lvl ==
              loaded.useCachedFunction_xfac_lvl,
          ctx, "xfac cache flag roundtrips exactly");
    check(saved.do_cache_runner_lvl == loaded.do_cache_runner_lvl,
          ctx, "runner cache flag roundtrips exactly");
}

template<class Settings>
void check_invalid_numbers(const Settings& settings, const std::string& path)
{
    settings.save(path);
    const auto valid = nlohmann::json::parse(std::ifstream(path));
    for (const char* name : {"nBit", "nb_iter", "bondDim", "nRookIter"}) {
        if (!valid.contains(name)) continue;
        for (const auto& bad : nlohmann::json::array({-1, 3.75, 4294967304LL, 1e100, true, "2"})) {
            auto input = valid;
            input[name] = bad;
            std::ofstream(path) << input;
            try {
                Settings loaded(path);
                check(false, name, "invalid JSON integer accepted: " + bad.dump());
            } catch (const std::invalid_argument&) {}
        }
    }
    std::filesystem::remove(path);
}

template<class Real>
void check_zero_reference()
{
    const Real inf = std::numeric_limits<Real>::infinity();
    const Real rel = xf_qd_detail::relative_error(Real(1), Real(0));
    Real mean, min, max;
    compute_stats(std::vector<Real>{Real(0), rel}, mean, min, max);
    check(rel == inf && mean == inf && max == inf && min == Real(0), "relative error",
          "a nonzero error at zero reference must remain visible");
    check(xf_qd_detail::relative_error(Real(0), Real(0)) == Real(0), "relative error", "zero match");
}

int main()
{
    std::filesystem::create_directories("test/xfac_quad_runner/output_param");
    const std::string path = "test/xfac_quad_runner/output_param/edge.json";
    check_invalid_numbers(TCI2_1D_runner_param<double>(4, 2, 4), path);
    check_invalid_numbers(ttci_runner_param<double>(2, 4), path);
    check_zero_reference<double>();
    check_zero_reference<dd_128>();
    check_zero_reference<float128>();

    using Complex = std::complex<double>;
    TCI2_1D_Runner<Complex, long long>::save_to_json(path, {2, -0.0}, {}, {});
    const auto endpoint = std::get<0>(load_fvalues_from_json<Complex>(path));
    check(endpoint.real() == 2 && std::signbit(endpoint.imag()), "metadata", "signed zero roundtrip");
    check(parse_complex_str<Complex>("(2e+00+-0e+00j)") == Complex(2), "metadata", "legacy signed zero");
    std::filesystem::remove(path);
    for (const char* text : {"", "()", "j", "(j)"}) {
        try {
            parse_complex_str<Complex>(text);
            check(false, "metadata", "empty complex string accepted");
        } catch (const std::runtime_error&) {}
    }

    test_roundtrip<double>("double");
    test_roundtrip<dd_128>("dd_128");
    test_roundtrip<float128>("float128");

    test_ttci_roundtrip<double>("double");
    test_ttci_roundtrip<dd_128>("dd_128");
    test_ttci_roundtrip<float128>("float128");

    return testing::finish("Runner parameter save/load roundtrip");
}
