#pragma once
#include <charconv>
#include <cmath>
#include <vector>
#include <tuple>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <type_traits>
#include <iostream>
#include <algorithm>
#include <nlohmann/json.hpp>

#include "type_double_double.h"
#include "type_float128_boost.h"

namespace qtgrid {

using json = nlohmann::json;

namespace qtgrid_precision_detail {

inline constexpr int guard_bits = 3;

template <typename Scalar>
bool is_finite(const Scalar& value)
{
    using std::isfinite;
    return static_cast<bool>(isfinite(value));
}

template <typename Scalar>
Scalar abs_value(const Scalar& value)
{
    using std::abs;
    return Scalar(abs(value));
}

template <typename Sint, typename Scalar>
Sint round_index_delta(const Scalar& t)
{
    // Ties go to the higher grid index, even to the left of the reference.
    // Split off the fraction so large exact integers stay unchanged.
    using std::floor;
    const bool negative = t < Scalar(0);
    const Scalar magnitude = abs_value(t);
    Scalar r = floor(magnitude);
    const Scalar fraction = magnitude - r;
    if (negative ? fraction > Scalar(0.5) : fraction >= Scalar(0.5))
        r += Scalar(1);
    if (negative)
        r = -r;

    if constexpr (std::is_same_v<Scalar, dd_128>) {
        // Both components are integral; the low component may be negative.
        return static_cast<Sint>(r._hi()) + static_cast<Sint>(r._lo());
    } else if constexpr (std::is_arithmetic_v<Sint> ||
                         std::is_same_v<Sint, __int128>) {
        return static_cast<Sint>(r);
    } else {
        return r.template convert_to<Sint>();
    }
}

} // namespace qtgrid_precision_detail

namespace qtgrid_detail {

// One owning, validated axis, shared by QTGrid and MultQTGrid.
template <typename Scalar, typename Sint>
struct GridAxis {
    Scalar a, b;
    int nBits;
    int dimension;  // Used for diagnostics; -1 for a standalone grid.
    Sint N;
    Scalar dx;
    Sint k_offset;
    Scalar x_ref;

    GridAxis(Scalar lower, Scalar upper, int bits, Sint offset = 0,
             std::optional<Scalar> reference = std::nullopt,
             std::optional<Scalar> saved_dx = std::nullopt, int dim = -1);
};

template <typename Sint>
inline constexpr int max_index_bits = std::min(126, std::numeric_limits<Sint>::digits - 1);

inline void check_bit_count(std::span<const int> bits, int expected)
{
    if (bits.size() != static_cast<std::size_t>(expected))
        throw std::invalid_argument("Expected " + std::to_string(expected)
                                    + " bits, got " + std::to_string(bits.size()));
}

template <typename Sint>
void check_index(Sint k, Sint N)
{
    if (k < 0 || k >= N)
        throw std::out_of_range("Grid index outside [0, N)");
}

// IDs are least-significant-bit first. Spans let a multidimensional grid
// read and write slices of a single concatenated ID without copying them.
template <typename Sint>
void index_to_id(Sint k, std::span<int> bits)
{
    if (bits.size() > max_index_bits<Sint>)
        throw std::invalid_argument("ID exceeds the index-type limit");
    check_index<Sint>(k, Sint(1) << bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i)
        bits[i] = (k >> i) & 1;
}

template <typename Sint>
std::vector<int> index_to_id(Sint k, int nBits)
{
    if (nBits < 0 || nBits > max_index_bits<Sint>)
        throw std::invalid_argument("Invalid ID width for the index type");
    std::vector<int> bits(nBits);
    index_to_id(k, std::span<int>(bits));
    return bits;
}

template <typename Sint>
Sint id_to_index(std::span<const int> bits, std::size_t bit_offset = 0)
{
    if (bits.size() > max_index_bits<Sint>)
        throw std::invalid_argument("ID exceeds the index-type limit");
    Sint k = 0;
    for (std::size_t i = 0; i < bits.size(); ++i) {
        const int bit = bits[i];
        if (bit != 0 && bit != 1)
            throw std::invalid_argument("bits[" + std::to_string(bit_offset + i)
                                        + "] must be 0 or 1");
        k |= Sint(bit) << i;
    }
    return k;
}

template <typename Scalar, typename Sint>
Sint coord_to_index(const Scalar& x, const GridAxis<Scalar, Sint>& axis)
{
    using qtgrid_precision_detail::abs_value;
    using qtgrid_precision_detail::is_finite;
    auto context = [dimension = axis.dimension] {
        return dimension < 0 ? std::string("coord_to_index: ")
                             : "coord_to_index: dimension " + std::to_string(dimension) + ": ";
    };
    if (!is_finite(x))
        throw std::invalid_argument(context() + "coordinate must be finite");

    const Scalar interval = axis.b - axis.a;
    if (!is_finite(interval) || !(interval > Scalar(0)))
        throw std::overflow_error(context() + "invalid grid interval");

    if (!is_finite(axis.dx) || !(axis.dx > Scalar(0)))
        throw std::overflow_error(context() + "invalid grid spacing");
    if (x == axis.a) return 0;
    if (x == axis.b) return axis.N - 1;
    if (x < axis.a || x > axis.b) {
        // Preserve the half-step tolerance without subtracting potentially
        // huge values of opposite signs (e.g. -1e308 and 1e308).
        const Scalar edge = x < axis.a ? axis.a : axis.b;
        const Scalar half_step = axis.dx / Scalar(2);
        const bool same_sign = (x < Scalar(0)) == (edge < Scalar(0));
        const bool near_edge = same_sign ? abs_value(Scalar(x - edge)) < half_step
                                         : abs_value(x) < half_step - abs_value(edge);
        if (near_edge)
            return x < axis.a ? Sint(0) : axis.N - 1;
        throw std::out_of_range(context() + "coordinate outside the grid");
    }

    // Invert x_ref + (k - k_offset) * dx without ever adding a potentially
    // enormous k_offset in floating point: that would erase small deltas.
    const Scalar t = (x - axis.x_ref) / axis.dx;
    const Sint k_offset = axis.k_offset;
    const Sint max_index = (std::numeric_limits<Sint>::max)();
    // This exact power of two covers every in-grid reference, including N.
    const Sint delta_limit = max_index / 2 + 1;
    if (!is_finite(t) || abs_value(t) > Scalar(delta_limit))
        throw std::overflow_error(context() + "invalid relative index");
    const Sint delta = qtgrid_precision_detail::round_index_delta<Sint>(t);
    if ((delta > 0 && k_offset > max_index - delta) ||
        (delta < 0 && k_offset < (std::numeric_limits<Sint>::lowest)() - delta))
        throw std::overflow_error(context() + "reference index addition overflow");
    const Sint k = k_offset + delta;
    if (k < 0 || k > axis.N)
        throw std::out_of_range(context() + "index outside the grid");
    return k == axis.N ? axis.N - 1 : k;
}

template <typename Scalar, typename Sint>
Scalar index_to_coord(Sint k, const GridAxis<Scalar, Sint>& axis)
{
    check_index(k, axis.N);
    const Sint offset = axis.k_offset;
    if (offset < 0 && k > (std::numeric_limits<Sint>::max)() + offset)
        throw std::overflow_error("index_to_coord: relative index overflow");
    return axis.x_ref + Scalar(k - offset) * axis.dx;
}

template <typename Scalar, typename Sint>
void coord_to_id(const Scalar& x, const GridAxis<Scalar, Sint>& axis, std::span<int> bits)
{
    index_to_id(coord_to_index(x, axis), bits);
}

template <typename Scalar, typename Sint>
Scalar id_to_coord(std::span<const int> bits, const GridAxis<Scalar, Sint>& axis,
                   std::size_t bit_offset = 0)
{
    return index_to_coord(id_to_index<Sint>(bits, bit_offset), axis);
}

} // namespace qtgrid_detail

namespace qtgrid_precision_detail {

template <typename Scalar>
Scalar power_of_two(const Scalar& value, int exponent)
{
    using std::ldexp;
    return Scalar(ldexp(value, exponent));
}

template <typename Scalar>
Scalar checked_spacing(const Scalar& interval, int bits, const std::string& context)
{
    const Scalar step = power_of_two(interval, -bits);
    if (!is_finite(step))
        throw std::overflow_error(context + ": grid spacing is not finite");
    if (!(step > Scalar(0)))
        throw std::underflow_error(context + ": grid spacing underflowed to zero");
    return step;
}

template <typename Scalar, typename Sint>
Scalar checked_volume(const std::vector<qtgrid_detail::GridAxis<Scalar, Sint>>& axes)
{
    // Keep the exponent separate so large and small axes can cancel even
    // when an intermediate product would overflow or underflow.
    Scalar fraction(1);
    long long exponent = 0;
    for (const auto& axis : axes) {
        const Scalar& step = axis.dx;
        int shift;
        if constexpr (std::is_same_v<Scalar, dd_128>) {
            // QD has no frexp. Extract the exponent from the high component,
            // but scale both components to preserve the low bits.
            std::frexp(step._hi(), &shift);
            fraction *= power_of_two(step, -shift);
        } else {
            using std::frexp;
            fraction *= frexp(step, &shift);
        }
        exponent += shift;
        if (fraction < Scalar(0.5)) {
            fraction *= Scalar(2);
            --exponent;
        }
    }

    using Limits = std::numeric_limits<Scalar>;
    if (exponent > Limits::max_exponent)
        throw std::overflow_error("MultQTGrid: cell volume overflow");
    if (exponent < Limits::min_exponent - Limits::digits)
        throw std::underflow_error("MultQTGrid: cell volume underflow");
    const Scalar volume = power_of_two(fraction, static_cast<int>(exponent));
    if (!is_finite(volume))
        throw std::overflow_error("MultQTGrid: cell volume overflow");
    if (!(volume > Scalar(0)))
        throw std::underflow_error("MultQTGrid: cell volume underflow");
    return volume;
}

template <typename Scalar>
void warn_if_precision_is_risky(const Scalar& a,
                                const Scalar& b,
                                const Scalar& x_ref,
                                int nBits,
                                int integer_max_bits,
                                const Scalar& dx,
                                const std::string& context)
{
    constexpr int scalar_bits = std::numeric_limits<Scalar>::digits;

    const Scalar interval = b - a;
    const Scalar magnitude = std::max(
        std::max(abs_value(a), abs_value(b)), abs_value(x_ref));
    const Scalar required_spacing =
        power_of_two(magnitude, 1 - scalar_bits + guard_bits);

    int scalar_max_bits = -1;
    Scalar candidate_spacing = interval;
    for (int bits = 0; bits <= 126; ++bits) {
        if (candidate_spacing <= Scalar(0) || candidate_spacing < required_spacing) break;
        scalar_max_bits = bits;
        candidate_spacing /= Scalar(2);
    }
    const int recommended_max = std::min(integer_max_bits, scalar_max_bits);

    auto warning = [&](const std::string& reason) {
        std::cerr << "[" << context << " precision warning] " << reason
                  << "; nBits=" << nBits
                  << ", scalar mantissa bits=" << scalar_bits
                  << ", guard bits=" << guard_bits
                  << ", recommended max nBits=" << recommended_max
                  << "\n";
    };

    const Scalar min_normal = Scalar((std::numeric_limits<Scalar>::min)());
    if (dx < min_normal) {
        warning("dx is subnormal and no longer has full mantissa precision");
    }
    if (dx < required_spacing) {
        warning("grid spacing is too small for reliable coordinate/index roundtrips");
    }
    if (a + dx == a || b - dx == b) {
        warning("adjacent endpoint coordinates alias in the scalar type");
    }
    if (x_ref + dx == x_ref || x_ref - dx == x_ref) {
        warning("adjacent coordinates alias around x_ref");
    }
}

} // namespace qtgrid_precision_detail

namespace qtgrid_json_detail {

// JSON numbers cannot reliably carry a 128-bit index. Use decimal text and
// parse directly into the destination type so narrowing never silently wraps.
template <typename Sint>
std::string encode_offset(Sint offset)
{
    char buffer[std::numeric_limits<Sint>::digits10 + 3];
    const auto [end, error] = std::to_chars(buffer, buffer + sizeof(buffer), offset);
    if (error != std::errc{})
        throw std::runtime_error("Cannot encode k_offset in grid JSON");
    return std::string(buffer, end);
}

template <typename Sint>
Sint decode_offset(const json& value)
{
    if (!value.is_string() && !value.is_number_integer())
        throw std::runtime_error("Expected an integer k_offset in grid JSON");
    const auto text = value.is_string() ? value.get<std::string>() : value.dump();
    Sint offset;
    const auto end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, offset);
    if (error != std::errc{} || ptr != end)
        throw std::runtime_error("Invalid or out-of-range k_offset in grid JSON");
    return offset;
}

inline std::string double_to_exact_string(double value)
{
    std::ostringstream oss;
    oss << std::scientific
        << std::setprecision(std::numeric_limits<double>::max_digits10)
        << value;
    return oss.str();
}

inline json encode_dd128_exact(const dd_128& value)
{
    return {
        {"hi", double_to_exact_string(value.x[0])},
        {"lo", double_to_exact_string(value.x[1])}
    };
}

template <typename Scalar>
Scalar decode_scalar(const json& value)
{
    if (value.is_number()) return Scalar(value.get<double>());
    if (!value.is_string())
        throw std::runtime_error("Expected a scalar in grid JSON");
    Scalar result;
    std::istringstream input(value.get<std::string>());
    if (!(input >> result) || !(input >> std::ws).eof())
        throw std::runtime_error("Invalid scalar in grid JSON");
    return result;
}

inline dd_128 decode_dd128_exact(const json& value)
{
    const double hi = decode_scalar<double>(value.at("hi"));
    const double lo = decode_scalar<double>(value.at("lo"));
    return dd_128(dd_real(hi, lo));
}

} // namespace qtgrid_json_detail

template <typename Scalar, typename Sint>
qtgrid_detail::GridAxis<Scalar, Sint>::GridAxis(
    Scalar lower, Scalar upper, int bits, Sint offset,
    std::optional<Scalar> reference, std::optional<Scalar> saved_dx, int dim)
    : a(lower), b(upper), nBits(bits), dimension(dim), k_offset(offset), x_ref(reference.value_or(lower))
{
    using qtgrid_precision_detail::is_finite;
    const std::string context = dimension < 0 ? "QTGrid" : "MultQTGrid dimension " + std::to_string(dimension);
    if (!is_finite(a) || !is_finite(b))
        throw std::invalid_argument(context + ": a and b must be finite");
    if (!(b > a))
        throw std::invalid_argument(context + ": require b > a");
    const Scalar interval = b - a;
    if (!is_finite(interval))
        throw std::overflow_error(context + ": b-a is not finite");
    if (nBits < 0 || nBits > max_index_bits<Sint>)
        throw std::invalid_argument(context + ": nBits must be in [0, "
            + std::to_string(max_index_bits<Sint>) + "] for the selected index type");

    N = Sint(1) << nBits;
    dx = qtgrid_precision_detail::checked_spacing(interval, nBits, context);
    if (saved_dx) {
        // Padding rounds b = a + N*dx. Allow endpoint rounding in the saved step.
        using qtgrid_precision_detail::abs_value;
        const Scalar scale = std::max({abs_value(a), abs_value(b), interval});
        const Scalar tolerance = std::max(
            qtgrid_precision_detail::power_of_two(
                scale, 2 - std::numeric_limits<Scalar>::digits - nBits),
            Scalar(std::numeric_limits<Scalar>::denorm_min()));
        if (!is_finite(*saved_dx) || !(*saved_dx > Scalar(0)) ||
            abs_value(Scalar(*saved_dx - dx)) > tolerance)
            throw std::runtime_error("Invalid or inconsistent dx in grid JSON");
        dx = *saved_dx;
    }

    if (!reference && k_offset != 0) {
        // Subtract the midpoint as an integer to preserve offsets like 2^74 + 1.
        if (a == -b && nBits > 0 && k_offset > 0 && k_offset <= N)
            x_ref = Scalar(k_offset - N / 2) * dx;
        else
            x_ref = a + Scalar(k_offset) * dx;
    }
    if (!is_finite(x_ref))
        throw std::invalid_argument(context + ": x_ref must be finite");

    qtgrid_precision_detail::warn_if_precision_is_risky(
        a, b, x_ref, nBits, max_index_bits<Sint>, dx, context);
    if (k_offset < Sint(0) || k_offset > N)
        std::cerr << "[" << context << " precision warning] k_offset is outside [0, N]"
                  << "; nBits=" << nBits << "\n";
    if (reference || k_offset != 0) {
        const Scalar represented_a = x_ref - Scalar(k_offset) * dx;
        using std::abs;
        if (abs(represented_a - a) > abs(dx) / Scalar(2))
            std::cerr << "[" << context << " precision warning] x_ref and k_offset are "
                         "inconsistent with a and dx; forward and inverse "
                         "coordinate mappings may disagree\n";
    }
}

// A single uniform axis. Integer index <-> ID conversions are exact even
// when the scalar type cannot distinguish distant coordinates.
template <typename Scalar, typename Sint>
class QTGrid {
    using Axis = qtgrid_detail::GridAxis<Scalar, Sint>;
    Axis axis_;

public:
    using scalar_type = Scalar;
    using index_type = Sint;

    QTGrid(Scalar a, Scalar b, int nBits, Sint k_offset = 0)
        : axis_(a, b, nBits, k_offset) {}

    QTGrid(Scalar a, Scalar b, int nBits, Sint k_offset, Scalar x_ref)
        : axis_(a, b, nBits, k_offset, x_ref) {}

    QTGrid(const std::string& filename) : axis_(parse_json(filename)) {}

    const Axis&   get_axis()     const { return axis_; }
    const Scalar& get_a()        const { return axis_.a; }
    const Scalar& get_b()        const { return axis_.b; }
    int           get_nBits()    const { return axis_.nBits; }
    Sint          get_N()        const { return axis_.N; }
    const Scalar& get_dx()       const { return axis_.dx; }
    Sint          get_k_offset() const { return axis_.k_offset; }
    Scalar        get_x_ref()    const { return axis_.x_ref; }

    std::vector<int> index_to_id(Sint k) const {
        return qtgrid_detail::index_to_id(k, axis_.nBits);
    }

    Sint id_to_index(const std::vector<int>& bits) const {
        qtgrid_detail::check_bit_count(bits, axis_.nBits);
        return qtgrid_detail::id_to_index<Sint>(bits);
    }

    Sint coord_to_index(const Scalar& x) const {
        return qtgrid_detail::coord_to_index(x, axis_);
    }

    Scalar index_to_coord(Sint k) const {
        return qtgrid_detail::index_to_coord(k, axis_);
    }

    std::vector<int> coord_to_id(Scalar x) const {
        std::vector<int> bits(axis_.nBits);
        qtgrid_detail::coord_to_id(x, axis_, bits);
        return bits;
    }

    Scalar id_to_coord(const std::vector<int>& bits) const {
        qtgrid_detail::check_bit_count(bits, axis_.nBits);
        return qtgrid_detail::id_to_coord(bits, axis_);
    }

    void save_json(const std::string& base) const
    {
        auto to_double_lossy = [](const Scalar& v) -> double {
            if constexpr (std::is_same_v<Scalar, dd_128>) {
                return v._hi();
            } else {
                return static_cast<double>(v);
            }
        };

        auto to_text = [](const Scalar& v) {
            std::ostringstream out;
            out << std::setprecision(std::numeric_limits<Scalar>::digits10 + 5) << v;
            return out.str();
        };

        const auto offset = qtgrid_json_detail::encode_offset(axis_.k_offset);
        json j = {{"nBits", axis_.nBits}, {"k_offset", offset},
                  {"a", to_double_lossy(axis_.a)}, {"b", to_double_lossy(axis_.b)},
                  {"x_ref", to_double_lossy(axis_.x_ref)}, {"dx", to_double_lossy(axis_.dx)}};
        json j_2 = {{"nBits", axis_.nBits}, {"k_offset", offset},
                    {"a", to_text(axis_.a)}, {"b", to_text(axis_.b)},
                    {"x_ref", to_text(axis_.x_ref)}, {"dx", to_text(axis_.dx)}};

        if constexpr (std::is_same_v<Scalar, dd_128>) {
            const json exact = {
                {"a", qtgrid_json_detail::encode_dd128_exact(axis_.a)},
                {"b", qtgrid_json_detail::encode_dd128_exact(axis_.b)},
                {"x_ref", qtgrid_json_detail::encode_dd128_exact(axis_.x_ref)},
                {"dx", qtgrid_json_detail::encode_dd128_exact(axis_.dx)}
            };
            j["dd128_exact"] = exact;
            j_2["dd128_exact"] = exact;
        } else if constexpr (std::is_same_v<Scalar, float128>) {
            // Keep the numeric fields for existing readers without narrowing
            // the grid to double when this library reloads the file.
            j["float128_exact"] = {{"a", j_2.at("a")}, {"b", j_2.at("b")},
                                   {"x_ref", j_2.at("x_ref")}, {"dx", j_2.at("dx")}};
        }

        std::ofstream file(base + "_grid.json");
        if (!file.is_open())
            throw std::runtime_error("Cannot open file");
        std::ofstream file_2(base + "_grid_E.json");
        if (!file_2.is_open())
            throw std::runtime_error("Cannot open file_2");
        file << j.dump(4);
        file_2 << j_2.dump(4);
    }

    Scalar delta_volume() const { return axis_.dx; }

    void update_padding_1h_bit() {
        // Increase range by 1 high bit, leaving a and dx unchanged.
        constexpr int integer_max_bits = qtgrid_detail::max_index_bits<Sint>;
        if (axis_.nBits + 1 > integer_max_bits)
            throw std::overflow_error(
                "update_padding_1h_bit: nBits would exceed the index-type limit");
        // Rebuild the boundary from the stored step, not a previously rounded b.
        const Scalar new_b = axis_.a + qtgrid_precision_detail::power_of_two(axis_.dx, axis_.nBits + 1);
        if (!qtgrid_precision_detail::is_finite(new_b) || !(new_b > axis_.b) ||
            !qtgrid_precision_detail::is_finite(Scalar(new_b - axis_.a)))
            throw std::overflow_error(
                "update_padding_1h_bit: extended endpoint or interval is not representable");

        axis_.b = new_b;
        ++axis_.nBits;
        axis_.N *= Sint(2);
        qtgrid_precision_detail::warn_if_precision_is_risky(
            axis_.a, axis_.b, axis_.x_ref, axis_.nBits, integer_max_bits, axis_.dx, "QTGrid");
    }

    void update_padding_1l_bit() {
        // Halving dx moves every old index k, including the reference, to 2*k.
        constexpr int integer_max_bits = qtgrid_detail::max_index_bits<Sint>;
        if (axis_.nBits + 1 > integer_max_bits)
            throw std::overflow_error(
                "update_padding_1l_bit: nBits would exceed the index-type limit");

        const Sint new_N = axis_.N * Sint(2);
        const Sint k_offset = axis_.k_offset;
        const Sint max_index = (std::numeric_limits<Sint>::max)();
        // For references outside the grid, both 2*k_offset and the largest
        // relative index (new_N - 1) - 2*k_offset must still fit in Sint.
        if (k_offset > max_index / 2 ||
            (k_offset < 0 && k_offset < (new_N - 1 - max_index) / 2))
            throw std::overflow_error(
                "update_padding_1l_bit: reference offset would overflow");

        // A previous high-bit padding may have rounded b. Preserve the
        // actual lattice rather than reconstructing its spacing from b-a.
        const Scalar new_dx = qtgrid_precision_detail::checked_spacing(
            axis_.dx, 1, "update_padding_1l_bit");
        if (!(new_dx < axis_.dx))
            throw std::underflow_error("update_padding_1l_bit: spacing cannot be reduced");

        axis_.dx = new_dx;
        axis_.k_offset *= Sint(2);
        axis_.N = new_N;
        ++axis_.nBits;
        qtgrid_precision_detail::warn_if_precision_is_risky(
            axis_.a, axis_.b, axis_.x_ref, axis_.nBits, integer_max_bits, axis_.dx, "QTGrid");
    }

    QTGrid build_dual_grid(bool centered = true) const {
        Scalar L = axis_.b - axis_.a;
        // df = 2*pi / L
        Scalar df = Scalar(2) * pi<Scalar>() / L;
        Scalar Lf = Scalar(axis_.N) * df;
        if (centered) {
            return QTGrid(-Lf / Scalar(2), Lf / Scalar(2), axis_.nBits,
                          axis_.N / Sint(2), Scalar(0));
        } else {
            return QTGrid(Scalar(0), Lf, axis_.nBits,
                          Sint(0), Scalar(0));
        }
    }

private:

    static Axis parse_json(const std::string& filename)
    {
        json j;
        std::ifstream file(filename);
        if (!file.is_open())
            throw std::runtime_error("Cannot open file");
        file >> j;
        const int nBits = j.at("nBits").get<int>();
        auto read_scalar = [&](const char* key) -> Scalar {
            if constexpr (std::is_same_v<Scalar, dd_128>) {
                if (j.contains("dd128_exact"))
                    return qtgrid_json_detail::decode_dd128_exact(j.at("dd128_exact").at(key));
            } else if constexpr (std::is_same_v<Scalar, float128>) {
                if (j.contains("float128_exact"))
                    return qtgrid_json_detail::decode_scalar<Scalar>(j.at("float128_exact").at(key));
            }
            return qtgrid_json_detail::decode_scalar<Scalar>(j.at(key));
        };
        const Scalar a = read_scalar("a");
        const Scalar b = read_scalar("b");
        // Older files may omit the spacing, or the reference pair as well.
        std::optional<Scalar> saved_dx;
        if (j.contains("dx")) saved_dx = read_scalar("dx");
        if (!j.contains("k_offset") && !j.contains("x_ref"))
            return Axis(a, b, nBits, Sint(0), std::nullopt, saved_dx);
        if (!j.contains("k_offset") || !j.contains("x_ref"))
            throw std::runtime_error("Grid JSON requires both k_offset and x_ref");
        return Axis(a, b, nBits, qtgrid_json_detail::decode_offset<Sint>(j.at("k_offset")),
                    read_scalar("x_ref"), saved_dx);
    }
};


// MultQTGrid: multi-dimensional extension of QTGrid.
// Represents a dim-dimensional uniform grid on [a[0],b[0]) x ... x [a[dim-1],b[dim-1])
// with 2^nBits[i] points along each dimension i.
// Bits from each dimension are concatenated (not interleaved), so tensorLen = sum(nBits).
template <typename Scalar, typename Sint>
class MultQTGrid {
public:
    using scalar_type = Scalar;
    using index_type = Sint;

private:
    using Axis = qtgrid_detail::GridAxis<Scalar, Sint>;
    std::vector<Axis> axes_;
    std::vector<int> bitOffsets{0};  // Prefix sums, including the total bit count.
    Scalar deltaVolume_;

    template <typename T>
    std::vector<T> collect(T Axis::*field) const {
        std::vector<T> values;
        values.reserve(axes_.size());
        for (const auto& axis : axes_) values.push_back(axis.*field);
        return values;
    }

public:
    int get_dim() const { return static_cast<int>(axes_.size()); }
    int get_tensorLen() const { return bitOffsets.back(); }
    Scalar delta_volume() const { return deltaVolume_; }

    // Use get_axis(i) for zero-copy access. Bulk getters return snapshots.
    const Axis& get_axis(std::size_t i) const { return axes_.at(i); }
    std::vector<Scalar> get_a() const { return collect(&Axis::a); }
    std::vector<Scalar> get_b() const { return collect(&Axis::b); }
    std::vector<int> get_nBits() const { return collect(&Axis::nBits); }
    std::vector<Sint> get_N() const { return collect(&Axis::N); }
    std::vector<Scalar> get_dx() const { return collect(&Axis::dx); }

    MultQTGrid(const std::vector<Scalar>& a, const std::vector<Scalar>& b,
               const std::vector<int>& nBits)
    {
        if (a.empty())
            throw std::invalid_argument("MultQTGrid: dimension must be > 0");
        if (b.size() != a.size() || nBits.size() != a.size())
            throw std::invalid_argument("MultQTGrid: a, b, nBits must have the same size");
        if (a.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::overflow_error("MultQTGrid: dimension overflow");

        axes_.reserve(a.size());
        bitOffsets.reserve(a.size() + 1);
        for (std::size_t i = 0; i < a.size(); ++i) {
            const auto& axis = axes_.emplace_back(a[i], b[i], nBits[i], Sint(0),
                                                 std::nullopt, std::nullopt, static_cast<int>(i));
            if (axis.nBits > std::numeric_limits<int>::max() - bitOffsets.back())
                throw std::overflow_error("MultQTGrid: tensorLen overflow");
            bitOffsets.push_back(bitOffsets.back() + axis.nBits);
        }
        deltaVolume_ = qtgrid_precision_detail::checked_volume(axes_);
    }

    MultQTGrid(const std::string& filename)
    {
        auto [a_, b_, nBits_] = parse_json(filename);
        *this = MultQTGrid(a_, b_, nBits_);
    }

    // A multidimensional index has one integer per axis, not one flattened
    // integer: the combined ID can be much wider than Sint.
    std::vector<int> index_to_id(const std::vector<Sint>& indices) const {
        check_dimension(indices.size());
        return make_id([&](int i, std::span<int> bits) {
            qtgrid_detail::index_to_id(indices[i], bits);
        });
    }

    std::vector<Sint> id_to_index(const std::vector<int>& bits) const {
        return read_id<Sint>(bits, [&](int i, std::span<const int> part) {
            return qtgrid_detail::id_to_index<Sint>(part, bitOffsets[i]);
        });
    }

    std::vector<Sint> coord_to_index(const std::vector<Scalar>& xs) const {
        check_dimension(xs.size());
        std::vector<Sint> indices(get_dim());
        for (int i = 0; i < get_dim(); ++i)
            indices[i] = qtgrid_detail::coord_to_index(xs[i], axes_[i]);
        return indices;
    }

    std::vector<Scalar> index_to_coord(const std::vector<Sint>& indices) const {
        check_dimension(indices.size());
        std::vector<Scalar> xs(get_dim());
        for (int i = 0; i < get_dim(); ++i)
            xs[i] = qtgrid_detail::index_to_coord(indices[i], axes_[i]);
        return xs;
    }

    std::vector<int> coord_to_id(const std::vector<Scalar>& xs) const {
        check_dimension(xs.size());
        return make_id([&](int i, std::span<int> bits) {
            qtgrid_detail::coord_to_id(xs[i], axes_[i], bits);
        });
    }

    std::vector<Scalar> id_to_coord(const std::vector<int>& bits) const {
        return read_id<Scalar>(bits, [&](int i, std::span<const int> part) {
            return qtgrid_detail::id_to_coord(part, axes_[i], bitOffsets[i]);
        });
    }

    void save_json(const std::string& base) const
    {
        json j;
        json j_2;

        auto to_double_lossy = [](const Scalar& v) -> double {
            if constexpr (std::is_same_v<Scalar, dd_128>) {
                return v._hi();
            } else {
                return static_cast<double>(v);
            }
        };

        // lossy JSON
        std::vector<double> a_lossy(get_dim()), b_lossy(get_dim());
        for (int i = 0; i < get_dim(); ++i) {
            a_lossy[i] = to_double_lossy(axes_[i].a);
            b_lossy[i] = to_double_lossy(axes_[i].b);
        }
        j["a"] = a_lossy;
        j["b"] = b_lossy;
        j["nBits"] = get_nBits();

        // exact JSON
        std::vector<std::string> a_exact(get_dim()), b_exact(get_dim());
        for (int i = 0; i < get_dim(); ++i) {
            std::ostringstream oss_a, oss_b;
            oss_a << std::setprecision(std::numeric_limits<Scalar>::digits10 + 5) << axes_[i].a;
            oss_b << std::setprecision(std::numeric_limits<Scalar>::digits10 + 5) << axes_[i].b;
            a_exact[i] = oss_a.str();
            b_exact[i] = oss_b.str();
        }
        j_2["a"] = a_exact;
        j_2["b"] = b_exact;
        j_2["nBits"] = j.at("nBits");

        if constexpr (std::is_same_v<Scalar, dd_128>) {
            json exact_a = json::array();
            json exact_b = json::array();
            for (const auto& axis : axes_) {
                exact_a.push_back(qtgrid_json_detail::encode_dd128_exact(axis.a));
                exact_b.push_back(qtgrid_json_detail::encode_dd128_exact(axis.b));
            }

            const json exact = {{"a", exact_a}, {"b", exact_b}};
            j["dd128_exact"] = exact;
            j_2["dd128_exact"] = exact;
        }

        std::ofstream file(base + "_multgrid.json");
        if (!file.is_open())
            throw std::runtime_error("Cannot open file");
        std::ofstream file_2(base + "_multgrid_E.json");
        if (!file_2.is_open())
            throw std::runtime_error("Cannot open file_2");
        file << j.dump(4);
        file_2 << j_2.dump(4);
    }

private:
    void check_dimension(std::size_t size) const {
        if (size != axes_.size())
            throw std::invalid_argument("Expected " + std::to_string(get_dim())
                                        + " components, got " + std::to_string(size));
    }

    template <typename Write>
    std::vector<int> make_id(Write write) const {
        std::vector<int> bits(get_tensorLen());
        for (int i = 0; i < get_dim(); ++i)
            write(i, std::span<int>(bits).subspan(bitOffsets[i], axes_[i].nBits));
        return bits;
    }

    template <typename Result, typename Read>
    std::vector<Result> read_id(std::span<const int> bits, Read read) const {
        qtgrid_detail::check_bit_count(bits, get_tensorLen());
        std::vector<Result> result(get_dim());
        for (int i = 0; i < get_dim(); ++i)
            result[i] = read(i, bits.subspan(bitOffsets[i], axes_[i].nBits));
        return result;
    }

    static std::tuple<std::vector<Scalar>, std::vector<Scalar>, std::vector<int>>
    parse_json(const std::string& filename)
    {
        json j;
        std::ifstream file(filename);
        if (!file.is_open())
            throw std::runtime_error("Cannot open file");
        file >> j;

        std::vector<int> nBits = j.at("nBits").get<std::vector<int>>();
        int dim = static_cast<int>(nBits.size());
        std::vector<Scalar> a(dim), b(dim);

        if constexpr (std::is_same_v<Scalar, dd_128>) {
            if (j.contains("dd128_exact")) {
                const auto& exact = j.at("dd128_exact");
                const auto& exact_a = exact.at("a");
                const auto& exact_b = exact.at("b");
                if (exact_a.size() != static_cast<std::size_t>(dim) ||
                    exact_b.size() != static_cast<std::size_t>(dim)) {
                    throw std::runtime_error("Invalid dd_128 exact multigrid dimensions");
                }

                for (int i = 0; i < dim; ++i) {
                    a[i] = qtgrid_json_detail::decode_dd128_exact(exact_a[i]);
                    b[i] = qtgrid_json_detail::decode_dd128_exact(exact_b[i]);
                }
                return {std::move(a), std::move(b), std::move(nBits)};
            }
        }

        bool a_is_string = j["a"].is_array() && j["a"].size() > 0 && j["a"][0].is_string();
        bool b_is_string = j["b"].is_array() && j["b"].size() > 0 && j["b"][0].is_string();

        for (int i = 0; i < dim; ++i) {
            if (a_is_string) {
                std::istringstream(j["a"][i].get<std::string>()) >> a[i];
            } else {
                a[i] = Scalar(j["a"][i].get<double>());
            }
            if (b_is_string) {
                std::istringstream(j["b"][i].get<std::string>()) >> b[i];
            } else {
                b[i] = Scalar(j["b"][i].get<double>());
            }
        }
        return {std::move(a), std::move(b), std::move(nBits)};
    }
};

} // namespace qtgrid
