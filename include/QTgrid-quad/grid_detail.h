#pragma once

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "type_double_double.h"
#include "type_float128_boost.h"

namespace qtgrid::detail {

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

// Each axis occupies one LSB-first slice of the ID. No per-axis allocations.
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
Sint id_to_index(std::span<const int> bits, std::size_t bit_offset = 0)
{
    if (bits.size() > max_index_bits<Sint>)
        throw std::invalid_argument("ID exceeds the index-type limit");
    // Read most significant first so even 128-bit indices need only a
    // single-bit shift. The width check guarantees each partial index fits.
    Sint k = 0;
    for (std::size_t i = bits.size(); i > 0; --i) {
        const int bit = bits[i - 1];
        if (bit != 0 && bit != 1)
            throw std::invalid_argument("bits[" + std::to_string(bit_offset + i - 1)
                                        + "] must be 0 or 1");
        k = (k << 1) | Sint(bit);
    }
    return k;
}

template <typename Scalar>
bool is_finite(const Scalar& value)
{
    using std::isfinite;
    return isfinite(value);
}

template <typename Scalar>
Scalar power_of_two(const Scalar& value, int exponent)
{
    using std::ldexp;
    return Scalar(ldexp(value, exponent));
}

template <typename Scalar>
Scalar checked_spacing(const Scalar& interval, int bits)
{
    const Scalar step = power_of_two(interval, -bits);
    if (!is_finite(step))
        throw std::overflow_error("Grid spacing is not finite");
    if (!(step > Scalar(0)))
        throw std::underflow_error("Grid spacing underflowed to zero");
    return step;
}

template <typename Sint, typename Scalar>
Sint round_index_delta(const Scalar& t)
{
    // Ties go to the higher index. Adding 0.5 before floor would change
    // large, exactly representable odd integers.
    using std::abs;
    using std::floor;
    const bool negative = t < Scalar(0);
    const Scalar magnitude = abs(t);
    Scalar r = floor(magnitude);
    const Scalar fraction = magnitude - r;
    if (negative ? fraction > Scalar(0.5) : fraction >= Scalar(0.5))
        r += Scalar(1);
    if (negative) r = -r;

    if constexpr (std::is_same_v<Scalar, dd_128>) {
        // Both components are integral; the low component may be negative.
        return static_cast<Sint>(r._hi()) + static_cast<Sint>(r._lo());
    } else if constexpr (std::is_arithmetic_v<Sint> || std::is_same_v<Sint, __int128>) {
        return static_cast<Sint>(r);
    } else {
        return r.template convert_to<Sint>();
    }
}

// Grids expose axes by const reference. Only construction and padding change
// the geometry, so coordinate conversions need only validate their inputs.
template <typename Scalar, typename Sint>
struct GridAxis {
    Scalar a, b;
    int nBits, dimension;
    Sint N;
    Scalar dx;
    Sint k_offset;
    Scalar x_ref;

    struct Options {
        Sint offset = 0;
        std::optional<Scalar> reference{};
        std::optional<Scalar> saved_dx{};
        int dimension = -1;
    };

    GridAxis(Scalar lower, Scalar upper, int bit_count, Options opts = {})
        : a(lower), b(upper), nBits(bit_count), dimension(opts.dimension),
          k_offset(opts.offset), x_ref(opts.reference.value_or(lower))
    {
        if (!is_finite(a) || !is_finite(b) || !(b > a))
            throw std::invalid_argument(context() + ": require finite bounds with b > a");
        const Scalar interval = b - a;
        if (!is_finite(interval))
            throw std::overflow_error(context() + ": b-a is not finite");
        if (nBits < 0 || nBits > max_index_bits<Sint>)
            throw std::invalid_argument(context() + ": nBits must be in [0, "
                                        + std::to_string(max_index_bits<Sint>) + "]");
        N = Sint(1) << nBits;
        dx = checked_spacing(interval, nBits);
        if (opts.saved_dx) restore_spacing(*opts.saved_dx, interval);

        if (!opts.reference && k_offset != 0) {
            // Subtract the midpoint as an integer to preserve offsets like 2^74 + 1.
            if (a == -b && nBits > 0 && k_offset > 0 && k_offset <= N)
                x_ref = Scalar(k_offset - N / 2) * dx;
            else
                x_ref = a + Scalar(k_offset) * dx;
        }
        if (!is_finite(x_ref))
            throw std::invalid_argument(context() + ": x_ref must be finite");
        if (opts.reference || k_offset != 0) {
            using std::abs;
            if (k_offset < 0 || k_offset > N)
                std::cerr << "[" << context() << " precision warning] k_offset is outside [0, N]\n";
            if (abs((x_ref - Scalar(k_offset) * dx) - a) > dx / Scalar(2))
                std::cerr << "[" << context() << " precision warning] x_ref and k_offset are "
                             "inconsistent with a and dx; coordinate mappings may disagree\n";
        }
        warn_if_risky();
    }

    Sint coord_to_index(const Scalar& x) const {
        using std::abs;
        if (!is_finite(x))
            throw std::invalid_argument(context() + ": coordinate must be finite");
        if (x == a) return 0;
        if (x == b) return N - 1;
        if (x < a || x > b) {
            // Avoid subtracting huge values of opposite signs at the boundary.
            const Scalar edge = x < a ? a : b;
            const Scalar half_step = dx / Scalar(2);
            const bool same_sign = (x < Scalar(0)) == (edge < Scalar(0));
            const bool near_edge = same_sign ? abs(x - edge) < half_step
                                             : abs(x) < half_step - abs(edge);
            if (near_edge) return x < a ? Sint(0) : N - 1;
            throw std::out_of_range(context() + ": coordinate outside the grid");
        }

        // Add the reference in integer arithmetic: a floating-point offset
        // could erase small deltas. Bound the delta before converting to Sint.
        const Scalar t = (x - x_ref) / dx;
        constexpr Sint max_index = (std::numeric_limits<Sint>::max)();
        if (!is_finite(t) || abs(t) > Scalar(max_index / 2 + 1))
            throw std::overflow_error(context() + ": invalid relative index");
        const Sint delta = round_index_delta<Sint>(t);
        if ((delta > 0 && k_offset > max_index - delta) ||
            (delta < 0 && k_offset < (std::numeric_limits<Sint>::lowest)() - delta))
            throw std::overflow_error(context() + ": reference index addition overflow");
        const Sint k = k_offset + delta;
        if (k < 0 || k > N)
            throw std::out_of_range(context() + ": index outside the grid");
        return k == N ? N - 1 : k;
    }

    Scalar index_to_coord(Sint k) const {
        check_index(k, N);
        if (k_offset < 0 && k > (std::numeric_limits<Sint>::max)() + k_offset)
            throw std::overflow_error("index_to_coord: relative index overflow");
        return x_ref + Scalar(k - k_offset) * dx;
    }

    void pad_high() {
        check_can_pad();
        // Rebuild from the step, not a previously rounded endpoint.
        const Scalar new_b = a + power_of_two(dx, nBits + 1);
        if (!is_finite(new_b) || !(new_b > b) || !is_finite(Scalar(new_b - a)))
            throw std::overflow_error("Extended endpoint or interval is not representable");
        b = new_b;
        finish_padding();
    }

    void pad_low() {
        check_can_pad();
        // Both 2*k_offset and the last relative index must fit, including
        // when the reference is outside the grid.
        constexpr Sint max_index = (std::numeric_limits<Sint>::max)();
        if (k_offset > max_index / 2 ||
            (k_offset < 0 && k_offset < (2 * N - 1 - max_index) / 2))
            throw std::overflow_error("Low-bit padding would overflow the reference offset");
        const Scalar new_dx = checked_spacing(dx, 1);
        if (!(new_dx < dx))
            throw std::underflow_error("Grid spacing cannot be reduced");
        dx = new_dx;
        k_offset *= 2;
        finish_padding();
    }

private:
    std::string context() const {
        return dimension < 0 ? "QTGrid" : "MultQTGrid dimension " + std::to_string(dimension);
    }

    void check_can_pad() const {
        if (nBits >= max_index_bits<Sint>)
            throw std::overflow_error("Padding would exceed the index-type limit");
    }

    void finish_padding() {
        ++nBits;
        N *= 2;
        warn_if_risky();
    }

    void restore_spacing(const Scalar& saved, const Scalar& interval) {
        // Padding rounds b = a + N*dx. Allow endpoint rounding in the saved step.
        using std::abs;
        const Scalar scale = std::max({abs(a), abs(b), interval});
        const Scalar tolerance = std::max(
            power_of_two(scale, 2 - std::numeric_limits<Scalar>::digits - nBits),
            Scalar(std::numeric_limits<Scalar>::denorm_min()));
        if (!is_finite(saved) || !(saved > Scalar(0)) || abs(saved - dx) > tolerance)
            throw std::runtime_error("Invalid or inconsistent dx in grid JSON");
        dx = saved;
    }

    void warn_if_risky() const {
        using std::abs;
        constexpr int guard_bits = 3;
        constexpr int digits = std::numeric_limits<Scalar>::digits;
        const Scalar magnitude = std::max({abs(a), abs(b), abs(x_ref)});
        const Scalar required = power_of_two(magnitude, 1 - digits + guard_bits);
        const bool subnormal = dx < Scalar((std::numeric_limits<Scalar>::min)());
        const bool too_fine = dx < required;
        const bool endpoints = a + dx == a || b - dx == b;
        const bool reference = x_ref + dx == x_ref || x_ref - dx == x_ref;
        if (!subnormal && !too_fine && !endpoints && !reference) return;

        // Estimate a safe global resolution only when reporting a warning.
        int recommended = -1;
        Scalar step = b - a;
        while (recommended < max_index_bits<Sint> && step > Scalar(0) && step >= required) {
            ++recommended;
            step = power_of_two(step, -1);
        }
        std::cerr << "[" << context() << " precision warning] nBits=" << nBits
                  << ", scalar mantissa bits=" << digits << ", guard bits=" << guard_bits
                  << ", recommended max nBits=" << recommended
                  << (subnormal ? "; dx is subnormal" : "")
                  << (too_fine ? "; coordinate/index roundtrips may be unreliable" : "")
                  << (endpoints ? "; adjacent endpoint coordinates alias" : "")
                  << (reference ? "; adjacent coordinates alias around x_ref" : "") << '\n';
    }
};

template <typename Scalar>
Scalar checked_volume(const std::vector<Scalar>& steps)
{
    // Keep the exponent separate so large and small axes can cancel even
    // when an intermediate product would overflow or underflow.
    Scalar fraction(1);
    long long exponent = 0;
    for (const Scalar& step : steps) {
        int shift;
        if constexpr (std::is_same_v<Scalar, dd_128>) {
            // QD has no frexp. Scale both components to preserve the low bits.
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

} // namespace qtgrid::detail
