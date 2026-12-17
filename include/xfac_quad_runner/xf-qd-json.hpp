#pragma once

#include <complex>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "xf-quad-param.hpp"

namespace xfac_quad_runner {

// Parse directly into Real, without an intermediate double or long double.
template<class Real>
Real parse_real_str(const std::string& text) {
    std::istringstream input(text);
    Real value;
    if (!(input >> value) || !(input >> std::ws).eof())
        throw std::runtime_error("Invalid real value: " + text);
    return value;
}

// Accept a+bi in the legacy 'j' notation, optionally wrapped in parentheses.
template<class Complex>
Complex parse_complex_str(const std::string& text) {
    using Real = typename Complex::value_type;
    std::string str = text;
    if (str.size() >= 2 && str.front() == '(' && str.back() == ')')
        str = str.substr(1, str.size() - 2);
    if (!str.empty() && str.back() == 'j') str.pop_back();
    for (std::size_t i = 1; i < str.size(); ++i) {
        if ((str[i] == '+' || str[i] == '-') && str[i-1] != 'e' && str[i-1] != 'E') {
            // Legacy writers emitted '+-0' for a negative imaginary zero.
            const auto start = i + (str.compare(i, 2, "+-") == 0 ? 1 : 0);
            return Complex(parse_real_str<Real>(str.substr(0, i)),
                           parse_real_str<Real>(str.substr(start)));
        }
    }
    throw std::runtime_error("Invalid complex value: " + text);
}

inline dd_128 load_dd128_exact_real(const nlohmann::json& j) {
    return xf_qd_detail::decode_dd128_exact(j);
}

inline Cdd_128 load_dd128_exact_complex(const nlohmann::json& j) {
    return {load_dd128_exact_real(j.at("real")), load_dd128_exact_real(j.at("imag"))};
}

namespace xf_qd_detail {

inline nlohmann::json encode_exact_complex(const Cdd_128& z) {
    return {{"real", encode_dd128_exact(z.real())}, {"imag", encode_dd128_exact(z.imag())}};
}

// Keep the 1D runner's formatting and metadata API separate from the fit.
template<class Real>
struct FValueIO {
    using Complex = std::complex<Real>;

    template<class T>
    static std::string to_string_stream(const T& value) {
        std::ostringstream os;
        os << value;
        return os.str();
    }

    static std::string to_string(const Real& value) {
        std::ostringstream os;
        os << std::scientific << std::setprecision(std::numeric_limits<Real>::digits10 + 5)
           << value;
        return os.str();
    }

    static std::string to_string(const Complex& z) {
        const auto imag = to_string(z.imag());
        return to_string(z.real()) + (imag.starts_with('-') ? "" : "+") + imag + "j";
    }

    template<class T>
    static std::string to_string(const std::vector<T>& values) {
        std::ostringstream os;
        os << '[' << std::scientific << std::setprecision(std::numeric_limits<Real>::digits10 + 5);
        for (std::size_t i = 0; i < values.size(); ++i) os << (i ? ", " : "") << values[i];
        return os.str() + ']';
    }

    template<class T>
    static std::string to_string_for_save(const std::vector<T>& values) {
        std::ostringstream os;
        os << '[';
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i) os << ", ";
            if constexpr (std::is_same_v<T, Complex>) os << "\"(" << to_string(values[i]) << ")\"";
            else os << '"' << to_string(values[i]) << '"';
        }
        return os.str() + ']';
    }

    static std::string double_to_exact_string(double value) { return real_to_string(value); }
    static void write_dd128_exact_real(std::ostream& out, const dd_128& value) {
        out << encode_dd128_exact(value);
    }
    static void write_dd128_exact_complex(std::ostream& out, const Cdd_128& value) {
        out << encode_exact_complex(value);
    }

    static void save_to_json(const std::string& filename, const Complex& value,
                             const std::vector<Real>& points, const std::vector<Complex>& values) {
        if (points.size() != values.size()) throw std::invalid_argument("Mismatched discontinuities");
        nlohmann::json data = {{"value", to_string(value)}, {"l_discontinuity", nlohmann::json::array()},
                               {"l_f_discontinuity", nlohmann::json::array()}};
        for (const auto& x : points) data["l_discontinuity"].push_back(to_string(x));
        for (const auto& z : values) data["l_f_discontinuity"].push_back("(" + to_string(z) + ")");
        if constexpr (std::is_same_v<Real, dd_128>) {
            auto& exact = data["dd128_exact"];
            exact["value"] = encode_exact_complex(value);
            exact["l_discontinuity"] = nlohmann::json::array();
            exact["l_f_discontinuity"] = nlohmann::json::array();
            for (const auto& x : points) exact["l_discontinuity"].push_back(encode_dd128_exact(x));
            for (const auto& z : values) exact["l_f_discontinuity"].push_back(encode_exact_complex(z));
        }
        std::ofstream file(filename);
        file << data.dump(2) << '\n';
        file.close();
        if (!file) throw std::runtime_error("Failed to write '" + filename + "'");
    }
};

} // namespace xf_qd_detail

/// Return the endpoint value, discontinuity positions and corresponding values.
template<class Complex>
std::tuple<Complex, std::vector<typename Complex::value_type>, std::vector<Complex>>
load_fvalues_from_json(const std::string& filename) {
    using Real = typename Complex::value_type;
    std::ifstream file(filename);
    if (!file) throw std::runtime_error("Cannot open '" + filename + "'");
    nlohmann::json data;
    file >> data;
    const bool exact = std::is_same_v<Real, dd_128> && data.contains("dd128_exact");
    const auto& fields = exact ? data.at("dd128_exact") : data;
    const auto& xs = fields.at("l_discontinuity");
    const auto& zs = fields.at("l_f_discontinuity");
    if (!xs.is_array() || !zs.is_array() || xs.size() != zs.size())
        throw std::runtime_error("Invalid discontinuity arrays in " + filename);
    auto decode = [exact](const nlohmann::json& z) -> Complex {
        if constexpr (std::is_same_v<Real, dd_128>) {
            if (exact) return load_dd128_exact_complex(z);
        }
        return parse_complex_str<Complex>(z.get<std::string>());
    };
    std::vector<Real> points;
    std::vector<Complex> values;
    for (const auto& x : xs) {
        if constexpr (std::is_same_v<Real, dd_128>) {
            if (exact) {
                points.push_back(load_dd128_exact_real(x));
                continue;
            }
        }
        points.push_back(parse_real_str<Real>(x.is_string() ? x.get<std::string>() : x.dump()));
    }
    for (const auto& z : zs) values.push_back(decode(z));
    return {decode(fields.at("value")), std::move(points), std::move(values)};
}

} // namespace xfac_quad_runner
