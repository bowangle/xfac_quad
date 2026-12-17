#pragma once

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <utility>
#include <nlohmann/json.hpp>
#include "grid_detail.h"

namespace qtgrid {
using json = nlohmann::json;

namespace serialization {

inline json read_json(const std::string& path)
{
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open " + path);
    return json::parse(file);
}

inline void write_json(const std::string& path, const json& data)
{
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Cannot open " + path);
    file << data.dump(4);
    file.close();
    if (!file) throw std::runtime_error("Cannot write " + path);
}

template <typename Sint>
int decode_bits(const json& value)
{
    // Check before narrowing: get<int>() accepts fractions and can wrap.
    if (!value.is_number_integer() || value < 0 ||
        value.get<std::uint64_t>() > detail::max_index_bits<Sint>)
        throw std::runtime_error("Invalid or out-of-range nBits in grid JSON");
    return value.get<int>();
}

// JSON numbers cannot reliably carry a 128-bit index. Parse decimal text
// directly into the destination type so narrowing never silently wraps.
template <typename Sint>
std::string encode_offset(Sint offset)
{
    char buffer[std::numeric_limits<Sint>::digits10 + 3];
    const auto [end, error] = std::to_chars(buffer, buffer + sizeof(buffer), offset);
    if (error != std::errc{}) throw std::runtime_error("Cannot encode k_offset");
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

template <typename Scalar>
std::string decimal(const Scalar& value)
{
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<Scalar>::digits10 + 5) << value;
    return out.str();
}

// The ordinary file keeps numeric fields for legacy readers. Both formats
// preserve all scalar bits, including the two separate doubles in dd_128.
struct GridJson {
    json numeric, text;

    void put_common(const char* key, json value) {
        numeric[key] = value;
        text[key] = std::move(value);
    }

    template <typename Scalar>
    void put(const char* key, const std::vector<Scalar>& values) {
        for (const auto& value : values) put(key, value, true);
    }

    template <typename Scalar>
    void put(const char* key, const Scalar& value, bool append = false) {
        auto store = [append](json& field, json item) {
            if (append) field.push_back(std::move(item));
            else field = std::move(item);
        };
        auto digits = decimal(value);
        if constexpr (std::is_same_v<Scalar, dd_128>) {
            store(numeric[key], value._hi());
            store(numeric["dd128_exact"][key], {{"hi", decimal(value._hi())},
                                                {"lo", decimal(value._lo())}});
        } else {
            store(numeric[key], static_cast<double>(value));
            if constexpr (std::is_same_v<Scalar, float128>)
                store(numeric["float128_exact"][key], digits);
        }
        store(text[key], std::move(digits));
    }

    void save(const std::string& base) {
        if (numeric.contains("dd128_exact")) text["dd128_exact"] = numeric.at("dd128_exact");
        write_json(base + ".json", numeric);
        write_json(base + "_E.json", text);
    }
};

template <typename Scalar>
const json& scalar_fields(const json& data)
{
    if constexpr (std::is_same_v<Scalar, dd_128>) {
        if (data.contains("dd128_exact")) return data.at("dd128_exact");
    } else if constexpr (std::is_same_v<Scalar, float128>) {
        if (data.contains("float128_exact")) return data.at("float128_exact");
    }
    return data;
}

template <typename Scalar>
Scalar decode_scalar(const json& value)
{
    if constexpr (std::is_same_v<Scalar, dd_128>) {
        if (value.is_object()) {
            const double hi = decode_scalar<double>(value.at("hi"));
            const double lo = decode_scalar<double>(value.at("lo"));
            if (!detail::is_finite(hi) || !detail::is_finite(lo))
                throw std::runtime_error("Nonfinite dd_128 component in grid JSON");
            return dd_128(dd_real(hi, lo));
        }
    }
    // Avoid narrowing integer bounds from legacy files through double.
    if (value.is_number_unsigned()) return Scalar(value.get<std::uint64_t>());
    if (value.is_number_integer()) return Scalar(value.get<std::int64_t>());
    if (value.is_number_float()) return Scalar(value.get<double>());
    if (!value.is_string()) throw std::runtime_error("Expected a scalar in grid JSON");
    const auto& text = value.get_ref<const std::string&>();
    std::istringstream input(text);
    // QD's stream extractor can silently accept a suffix after an exponent.
    // Validate legacy decimal syntax separately, then parse the original text.
    std::conditional_t<std::is_same_v<Scalar, dd_128>, long double, Scalar> result;
    if (!(input >> result) || !(input >> std::ws).eof())
        throw std::runtime_error("Invalid scalar in grid JSON");
    if constexpr (std::is_same_v<Scalar, dd_128>) {
        const auto begin = text.find_first_not_of(" \t\r\n");
        const auto end = text.find_last_not_of(" \t\r\n");
        return dd_128(dd_real(text.substr(begin, end - begin + 1).c_str()));
    } else {
        return result;
    }
}

} // namespace serialization
} // namespace qtgrid
