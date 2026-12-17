#pragma once

#include "grid_detail.h"
#include "grid_json.h"

namespace qtgrid {

// Integer index <-> ID conversions are exact even when the scalar type
// cannot distinguish coordinates far from the reference.
template <typename Scalar, typename Sint>
class QTGrid {
    using Axis = detail::GridAxis<Scalar, Sint>;
    Axis axis_;

public:
    using scalar_type = Scalar;
    using index_type = Sint;

    QTGrid(Scalar a, Scalar b, int nBits, Sint k_offset = 0)
        : axis_(a, b, nBits, {.offset = k_offset}) {}

    QTGrid(Scalar a, Scalar b, int nBits, Sint k_offset, Scalar x_ref)
        : axis_(a, b, nBits, {.offset = k_offset, .reference = x_ref}) {}

    QTGrid(const std::string& filename) : axis_(parse_json(filename)) {}

    const Axis&   get_axis()     const { return axis_; }
    const Scalar& get_a()        const { return axis_.a; }
    const Scalar& get_b()        const { return axis_.b; }
    int           get_nBits()    const { return axis_.nBits; }
    Sint          get_N()        const { return axis_.N; }
    const Scalar& get_dx()       const { return axis_.dx; }
    Sint          get_k_offset() const { return axis_.k_offset; }
    Scalar        get_x_ref()    const { return axis_.x_ref; }
    Scalar        delta_volume() const { return axis_.dx; }

    std::vector<int> index_to_id(Sint k) const {
        std::vector<int> bits(axis_.nBits);
        detail::index_to_id(k, bits);
        return bits;
    }

    Sint id_to_index(const std::vector<int>& bits) const {
        detail::check_bit_count(bits, axis_.nBits);
        return detail::id_to_index<Sint>(bits);
    }

    Sint coord_to_index(const Scalar& x) const { return axis_.coord_to_index(x); }
    Scalar index_to_coord(Sint k) const { return axis_.index_to_coord(k); }
    std::vector<int> coord_to_id(Scalar x) const { return index_to_id(coord_to_index(x)); }
    Scalar id_to_coord(const std::vector<int>& bits) const { return index_to_coord(id_to_index(bits)); }

    void update_padding_1h_bit() { axis_.pad_high(); }
    void update_padding_1l_bit() { axis_.pad_low(); }

    QTGrid build_dual_grid(bool centered = true) const {
        const Scalar df = Scalar(2) * pi<Scalar>() / (axis_.b - axis_.a);
        const Scalar length = Scalar(axis_.N) * df;
        if (centered)
            return QTGrid(-length / Scalar(2), length / Scalar(2), axis_.nBits,
                          axis_.N / Sint(2), Scalar(0));
        return QTGrid(Scalar(0), length, axis_.nBits, Sint(0), Scalar(0));
    }

    void save_json(const std::string& base) const {
        serialization::GridJson data;
        data.put_common("nBits", axis_.nBits);
        data.put_common("k_offset", serialization::encode_offset(axis_.k_offset));
        data.put("a", axis_.a);
        data.put("b", axis_.b);
        data.put("x_ref", axis_.x_ref);
        data.put("dx", axis_.dx);
        data.save(base + "_grid");
    }

private:
    static Axis parse_json(const std::string& filename) {
        const json data = serialization::read_json(filename);
        const int bits = serialization::decode_bits<Sint>(data.at("nBits"));
        const auto& fields = serialization::scalar_fields<Scalar>(data);
        auto read = [&](const char* key) { return serialization::decode_scalar<Scalar>(fields.at(key)); };

        // Older files may omit the spacing, or the reference pair as well.
        typename Axis::Options opts;
        if (data.contains("dx")) opts.saved_dx = read("dx");
        if (data.contains("k_offset") != data.contains("x_ref"))
            throw std::runtime_error("Grid JSON requires both k_offset and x_ref");
        if (data.contains("k_offset")) {
            opts.offset = serialization::decode_offset<Sint>(data.at("k_offset"));
            opts.reference = read("x_ref");
        }
        return Axis(read("a"), read("b"), bits, opts);
    }
};

// Multidimensional indices have one integer per axis. The concatenated
// (not interleaved) ID can be much wider than Sint.
template <typename Scalar, typename Sint>
class MultQTGrid {
    using Axis = detail::GridAxis<Scalar, Sint>;
    std::vector<Axis> axes_;
    std::vector<int> bitOffsets;  // Prefix sums, including the total bit count.
    Scalar deltaVolume_;

    // Geometry is immutable. Keep contiguous columns for the original
    // const-vector API without allocating or populating caches on reads.
    std::vector<Scalar> a_, b_, dx_;
    std::vector<int> nBits_;
    std::vector<Sint> N_;

public:
    using scalar_type = Scalar;
    using index_type = Sint;

    MultQTGrid(std::vector<Scalar> a, std::vector<Scalar> b, std::vector<int> nBits)
        : a_(std::move(a)), b_(std::move(b)), nBits_(std::move(nBits))
    {
        if (a_.empty())
            throw std::invalid_argument("MultQTGrid: dimension must be > 0");
        if (b_.size() != a_.size() || nBits_.size() != a_.size())
            throw std::invalid_argument("MultQTGrid: a, b, nBits must have the same size");
        if (a_.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::overflow_error("MultQTGrid: dimension overflow");

        axes_.reserve(a_.size());
        N_.reserve(a_.size());
        dx_.reserve(a_.size());
        bitOffsets.reserve(a_.size() + 1);
        bitOffsets.push_back(0);
        for (int i = 0; i < static_cast<int>(a_.size()); ++i) {
            const auto& axis = axes_.emplace_back(a_[i], b_[i], nBits_[i],
                                                  typename Axis::Options{.dimension = i});
            if (axis.nBits > std::numeric_limits<int>::max() - bitOffsets.back())
                throw std::overflow_error("MultQTGrid: tensorLen overflow");
            bitOffsets.push_back(bitOffsets.back() + axis.nBits);
            N_.push_back(axis.N);
            dx_.push_back(axis.dx);
        }
        deltaVolume_ = detail::checked_volume(dx_);
    }

    MultQTGrid(const std::string& filename) : MultQTGrid(parse_json(filename)) {}

    int get_dim() const { return static_cast<int>(axes_.size()); }
    int get_tensorLen() const { return bitOffsets.back(); }
    Scalar delta_volume() const { return deltaVolume_; }
    const Axis& get_axis(std::size_t i) const { return axes_.at(i); }
    const std::vector<Scalar>& get_a() const { return a_; }
    const std::vector<Scalar>& get_b() const { return b_; }
    const std::vector<int>& get_nBits() const { return nBits_; }
    const std::vector<Sint>& get_N() const { return N_; }
    const std::vector<Scalar>& get_dx() const { return dx_; }

    std::vector<Sint> coord_to_index(const std::vector<Scalar>& xs) const {
        check_dimension(xs.size());
        std::vector<Sint> indices(get_dim());
        for (int i = 0; i < get_dim(); ++i)
            indices[i] = axes_[i].coord_to_index(xs[i]);
        return indices;
    }

    std::vector<Scalar> index_to_coord(const std::vector<Sint>& indices) const {
        check_dimension(indices.size());
        std::vector<Scalar> xs(get_dim());
        for (int i = 0; i < get_dim(); ++i)
            xs[i] = axes_[i].index_to_coord(indices[i]);
        return xs;
    }

    std::vector<int> index_to_id(const std::vector<Sint>& indices) const {
        check_dimension(indices.size());
        return make_id([&](int i) { return indices[i]; });
    }

    std::vector<Sint> id_to_index(const std::vector<int>& bits) const {
        return read_id<Sint>(bits, [](int, Sint k) { return k; });
    }

    std::vector<int> coord_to_id(const std::vector<Scalar>& xs) const {
        check_dimension(xs.size());
        return make_id([&](int i) { return axes_[i].coord_to_index(xs[i]); });
    }

    std::vector<Scalar> id_to_coord(const std::vector<int>& bits) const {
        return read_id<Scalar>(bits, [&](int i, Sint k) { return axes_[i].index_to_coord(k); });
    }

    void save_json(const std::string& base) const {
        serialization::GridJson data;
        data.put_common("nBits", nBits_);
        data.put("a", a_);
        data.put("b", b_);
        data.save(base + "_multgrid");
    }

private:
    void check_dimension(std::size_t size) const {
        if (size != axes_.size())
            throw std::invalid_argument("Expected " + std::to_string(get_dim())
                                        + " components, got " + std::to_string(size));
    }

    template <typename Index>
    std::vector<int> make_id(Index index) const {
        std::vector<int> bits(get_tensorLen());
        for (int i = 0; i < get_dim(); ++i)
            detail::index_to_id(index(i), std::span<int>(bits).subspan(bitOffsets[i], axes_[i].nBits));
        return bits;
    }

    template <typename Result, typename Convert>
    std::vector<Result> read_id(std::span<const int> bits, Convert convert) const {
        detail::check_bit_count(bits, get_tensorLen());
        std::vector<Result> result(get_dim());
        for (int i = 0; i < get_dim(); ++i) {
            const auto part = bits.subspan(bitOffsets[i], axes_[i].nBits);
            result[i] = convert(i, detail::id_to_index<Sint>(part, bitOffsets[i]));
        }
        return result;
    }

    static MultQTGrid parse_json(const std::string& filename) {
        const json data = serialization::read_json(filename);
        const auto& widths = data.at("nBits");
        const auto& fields = serialization::scalar_fields<Scalar>(data);
        if (!widths.is_array() || widths.empty())
            throw std::runtime_error("Expected a nonempty nBits array in multigrid JSON");
        const auto dim = widths.size();
        auto read_column = [&](const char* key) {
            const auto& values = data.at(key);
            const auto& selected = fields.at(key);
            if (!values.is_array() || values.size() != dim ||
                !selected.is_array() || selected.size() != dim)
                throw std::runtime_error("Inconsistent dimensions in multigrid JSON");
            std::vector<Scalar> column;
            column.reserve(dim);
            for (const auto& value : selected)
                column.push_back(serialization::decode_scalar<Scalar>(value));
            return column;
        };
        std::vector<int> bits;
        bits.reserve(dim);
        for (const auto& width : widths) bits.push_back(serialization::decode_bits<Sint>(width));
        return MultQTGrid(read_column("a"), read_column("b"), std::move(bits));
    }
};

} // namespace qtgrid
