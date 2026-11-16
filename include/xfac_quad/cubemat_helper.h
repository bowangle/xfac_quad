#pragma once
#include "type_double_double.h"
#include <Eigen/Dense>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <limits>
#include <complex>
#include <type_traits>

namespace xfac_quad {

using std::vector;

// ============================================================
// Tensor3D<T> — replacement for arma::Cube<T>
// ============================================================
template<typename T>
struct Tensor3D {
    using MatrixX = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
    using Stride_dim = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;

    Eigen::Index n_rows, n_cols, n_slices;  // matching Armadillo naming
    std::vector<T> data;

    Tensor3D() : n_rows(0), n_cols(0), n_slices(0) {}
    Tensor3D(Eigen::Index r, Eigen::Index c, Eigen::Index s)
        : n_rows(r), n_cols(c), n_slices(s), data(r * c * s) {}
    /// Construct from raw data (copies)
    Tensor3D(T const* ptr, size_t r, size_t c, size_t s)
        : n_rows(static_cast<Eigen::Index>(r))
        , n_cols(static_cast<Eigen::Index>(c))
        , n_slices(static_cast<Eigen::Index>(s))
        , data(ptr, ptr + r*c*s) {}

    [[nodiscard]] inline Eigen::Index idx(Eigen::Index i, Eigen::Index j, Eigen::Index k) const {
        return k * n_rows * n_cols + j * n_rows + i;
    }

    T& operator()(Eigen::Index i, Eigen::Index j, Eigen::Index k) {
        return data[idx(i, j, k)];
    }
    const T& operator()(Eigen::Index i, Eigen::Index j, Eigen::Index k) const {
        return data[idx(i, j, k)];
    }

    // ---- slice views (matching Armadillo's .slice(k)) ----
    Eigen::Map<MatrixX> slice(Eigen::Index k) {
        return Eigen::Map<MatrixX>(data.data() + k * n_rows * n_cols, n_rows, n_cols);
    }
    Eigen::Map<const MatrixX> slice_const(Eigen::Index k) const {
        return Eigen::Map<const MatrixX>(data.data() + k * n_rows * n_cols, n_rows, n_cols);
    }
    MatrixX slice_copy(Eigen::Index k) const {
        return slice_const(k).eval();
    }

    // ---- col(j) = column as matrix (Armadillo: .col(j)) ----
    Eigen::Map<MatrixX, 0, Stride_dim> col_as_mat(Eigen::Index j) {
        return Eigen::Map<MatrixX, 0, Stride_dim>(
            data.data() + j * n_rows, n_rows, n_slices,
            Stride_dim(n_rows * n_cols, 1));
    }
    Eigen::Map<const MatrixX, 0, Stride_dim> col_as_mat_const(Eigen::Index j) const {
        return Eigen::Map<const MatrixX, 0, Stride_dim>(
            data.data() + j * n_rows, n_rows, n_slices,
            Stride_dim(n_rows * n_cols, 1));
    }
    MatrixX col_as_mat_copy(Eigen::Index j) const {
        return col_as_mat_const(j).eval();
    }

    // ---- row_as_mat(i) (Armadillo) ----
    Eigen::Map<MatrixX, 0, Stride_dim> row_as_mat(Eigen::Index i) {
        return Eigen::Map<MatrixX, 0, Stride_dim>(
            data.data() + i, n_cols, n_slices,
            Stride_dim(n_rows * n_cols, n_rows));
    }
    Eigen::Map<const MatrixX, 0, Stride_dim> row_as_mat_const(Eigen::Index i) const {
        return Eigen::Map<const MatrixX, 0, Stride_dim>(
            data.data() + i, n_cols, n_slices,
            Stride_dim(n_rows * n_cols, n_rows));
    }
    MatrixX row_as_mat_copy(Eigen::Index i) const {
        return row_as_mat_const(i).eval();
    }

    // ---- zero-copy matrix views, with column-major packed indices ----
    // B(i, j + n_cols*k) = A(i,j,k), shape (n_rows, n_cols*n_slices).
    Eigen::Map<MatrixX> flatten_as_matrix1() {
        return Eigen::Map<MatrixX>(data.data(), n_rows, n_cols * n_slices);
    }
    Eigen::Map<const MatrixX> flatten_as_matrix1_const() const {
        return Eigen::Map<const MatrixX>(data.data(), n_rows, n_cols * n_slices);
    }

    // B(i + n_rows*j, k) = A(i,j,k), shape (n_rows*n_cols, n_slices).
    Eigen::Map<MatrixX> flatten_as_matrix2() {
        return Eigen::Map<MatrixX>(data.data(), n_rows * n_cols, n_slices);
    }
    Eigen::Map<const MatrixX> flatten_as_matrix2_const() const {
        return Eigen::Map<const MatrixX>(data.data(), n_rows * n_cols, n_slices);
    }

    // Merge the middle axis with the first axis when true, or the last axis
    // when false. Views alias this tensor's storage; the copy owns its data.
    // These operations do not permute axes or conjugate complex values.
    Eigen::Map<MatrixX> flatten_middle(bool merge_with_first) {
        return merge_with_first ? flatten_as_matrix2() : flatten_as_matrix1();
    }
    Eigen::Map<const MatrixX> flatten_middle_const(bool merge_with_first) const {
        return merge_with_first ? flatten_as_matrix2_const() : flatten_as_matrix1_const();
    }
    MatrixX flatten_middle_copy(bool merge_with_first) const {
        return flatten_middle_const(merge_with_first).eval();
    }
};

// ================================================
//              printing Tensor3D
// =================================================
template<typename T>
std::ostream& operator<<(std::ostream& os, const Tensor3D<T>& X)
{
    os << "[" << X.n_rows << " " << X.n_cols << " " << X.n_slices << "]\n\n";
    for (Eigen::Index id_left = 0; id_left < X.n_rows; ++id_left)
    {
        os << "[ ";   // slice start
        for (Eigen::Index id_phys = 0; id_phys < X.n_cols; ++id_phys)
        {
            os << "[ ";
            for (Eigen::Index id_right = 0; id_right < X.n_slices; ++id_right)
                os << "(" << X(id_left,id_phys,id_right).real() << "," << X(id_left,id_phys,id_right).imag() << ") ";
            os << "]\n";
        }
        os << "]\n\n"; // slice end
    }
    return os;
}
template<typename T>
std::ostream& operator<<(std::ostream& out,
                         const std::vector<Tensor3D<T>>& Xs)
{
    // Keep streamed serialization identical to TT::save, including the exact
    // dd_128 trailer when required.
    save_Tensor3D_to_arma(out, Xs);
    return out;
}

// ============================================================
// Helper functions matching xfac's cubemat_helper.h
// ============================================================

/// Unfold with axis cube_pos as columns; pack the other axes in column-major order.
/// For a tensor A(i,j,k) of shape (I,J,K), the matrix B satisfies:
/// cube_pos == 0: B(j + J*k, i) = A(i,j,k), shape (J*K, I).
/// cube_pos == 1: B(i + I*k, j) = A(i,j,k), shape (I*K, J).
/// cube_pos == 2: B(i + I*j, k) = A(i,j,k), shape (I*J, K).
/// The result owns its data; no complex conjugation is performed.
template<class T>
typename Tensor3D<T>::MatrixX cubeToMat_R(Tensor3D<T> const& A, int cube_pos)
{
    if (cube_pos < 0 || cube_pos > 2)
        throw std::invalid_argument("cube_pos must be 0, 1 or 2");
    const Eigen::Index dimensions[] = {A.n_rows, A.n_cols, A.n_slices};
    const Eigen::Index packed_size = cube_pos == 0 ? A.n_cols * A.n_slices
                                 : cube_pos == 1 ? A.n_rows * A.n_slices
                                                 : A.n_rows * A.n_cols;
    typename Tensor3D<T>::MatrixX result(packed_size, dimensions[cube_pos]);
    for (Eigen::Index k = 0; k < A.n_slices; ++k)
        for (Eigen::Index j = 0; j < A.n_cols; ++j)
            for (Eigen::Index i = 0; i < A.n_rows; ++i) {
                if (cube_pos == 0) result(j + A.n_cols*k, i) = A(i, j, k);
                else if (cube_pos == 1) result(i + A.n_rows*k, j) = A(i, j, k);
                else result(i + A.n_rows*j, k) = A(i, j, k);
            }
    return result;
}

/// Unfold with axis cube_pos as rows, without conjugating complex values.
/// For a tensor A(i,j,k) of shape (I,J,K), the matrix B satisfies:
/// cube_pos == 0: B(i, j + J*k) = A(i,j,k), shape (I, J*K).
/// cube_pos == 1: B(j, i + I*k) = A(i,j,k), shape (J, I*K).
/// cube_pos == 2: B(k, i + I*j) = A(i,j,k), shape (K, I*J).
/// Currently builds the right unfolding, then copies its transpose into the result.
template<class T>
typename Tensor3D<T>::MatrixX cubeToMat_L(Tensor3D<T> const& A, int cube_pos)
{
    return cubeToMat_R(A, cube_pos).transpose().eval();
}

/// Reverse cubeToMat_R; shape = {I,J,K} contains the output tensor dimensions.
/// Reconstruct tensor B(i,j,k) from matrix A, using column-major packed indices:
/// cube_pos == 0: B(i,j,k) = A(j + J*k, i), input shape (J*K, I).
/// cube_pos == 1: B(i,j,k) = A(i + I*k, j), input shape (I*K, J).
/// cube_pos == 2: B(i,j,k) = A(i + I*j, k), input shape (I*J, K).
/// The result owns its data; the input matrix is not modified.
template<class Derived>
Tensor3D<typename Derived::Scalar> matToCube_R(Eigen::MatrixBase<Derived> const& A,
                                               std::vector<Eigen::Index> const& shape,
                                               int cube_pos)
{
    if (cube_pos < 0 || cube_pos > 2)
        throw std::invalid_argument("cube_pos must be 0, 1 or 2");
    if (shape.size() != 3 || shape[0] < 0 || shape[1] < 0 || shape[2] < 0)
        throw std::invalid_argument("matToCube_R: expected three nonnegative dimensions");
    const Eigen::Index packed_size = cube_pos == 0 ? shape[1] * shape[2]
                                 : cube_pos == 1 ? shape[0] * shape[2]
                                                 : shape[0] * shape[1];
    if (A.rows() != packed_size || A.cols() != shape[cube_pos])
        throw std::invalid_argument("matToCube_R: matrix dimensions do not match shape");
    Tensor3D<typename Derived::Scalar> result(shape[0], shape[1], shape[2]);
    for (Eigen::Index k = 0; k < shape[2]; ++k)
        for (Eigen::Index j = 0; j < shape[1]; ++j)
            for (Eigen::Index i = 0; i < shape[0]; ++i) {
                if (cube_pos == 0) result(i, j, k) = A(j + shape[1]*k, i);
                else if (cube_pos == 1) result(i, j, k) = A(i + shape[0]*k, j);
                else result(i, j, k) = A(i + shape[0]*j, k);
            }
    return result;
}

/// Reverse cubeToMat_L; shape = {I,J,K} contains the output tensor dimensions.
/// Reconstruct tensor B(i,j,k) from matrix A, using column-major packed indices:
/// cube_pos == 0: B(i,j,k) = A(i, j + J*k), input shape (I, J*K).
/// cube_pos == 1: B(i,j,k) = A(j, i + I*k), input shape (J, I*K).
/// cube_pos == 2: B(i,j,k) = A(k, i + I*j), input shape (K, I*J).
/// Uses a lazy, non-conjugating transpose: no intermediate matrix copy is needed.
template<class Derived>
Tensor3D<typename Derived::Scalar> matToCube_L(Eigen::MatrixBase<Derived> const& A,
                                               std::vector<Eigen::Index> const& shape,
                                               int cube_pos)
{
    return matToCube_R(A.transpose(), shape, cube_pos);
}

/// Select the physical index on the third axis, retaining a singleton third axis.
template<class T>
Tensor3D<T> cube_eval(Tensor3D<T> const& M, int slice_index)
{
    if (slice_index < 0 || slice_index >= M.n_slices)
        throw std::out_of_range("cube_eval: slice index out of range");
    Tensor3D<T> result(M.n_rows, M.n_cols, 1);
    result.slice(0) = M.slice_const(slice_index);
    return result;
}

/// Contract axis cube_pos with a column vector, retaining that axis with size one.
/// This is a bilinear contraction: complex values are not conjugated.
template<class T, class Derived>
Tensor3D<T> cube_vec(Tensor3D<T> const& a, Eigen::MatrixBase<Derived> const& b, int cube_pos)
{
    static_assert(std::is_same_v<T, typename Derived::Scalar>,
                  "cube_vec: tensor and vector must have the same scalar type");
    if (cube_pos < 0 || cube_pos > 2)
        throw std::invalid_argument("cube_pos must be 0, 1 or 2");
    const Eigen::Index dimensions[] = {a.n_rows, a.n_cols, a.n_slices};
    if (b.cols() != 1 || b.rows() != dimensions[cube_pos])
        throw std::invalid_argument("cube_vec: vector size does not match contracted axis");

    Tensor3D<T> result(cube_pos == 0 ? 1 : a.n_rows,
                       cube_pos == 1 ? 1 : a.n_cols,
                       cube_pos == 2 ? 1 : a.n_slices);
    if (cube_pos == 0) {
        for (Eigen::Index k = 0; k < a.n_slices; ++k)
            result.slice(k) = b.transpose() * a.slice_const(k);
    } else if (cube_pos == 1) {
        for (Eigen::Index k = 0; k < a.n_slices; ++k)
            result.slice(k) = a.slice_const(k) * b;
    } else {
        using Col = Eigen::Matrix<T, Eigen::Dynamic, 1>;
        Eigen::Map<Col> flattened(result.data.data(), a.n_rows * a.n_cols);
        flattened = a.flatten_as_matrix2_const() * b;
    }
    return result;
}

// ============================================================
// Save / Load (Armadillo-compatible format)
// ============================================================
template<typename RealT>
RealT parse_real(const std::string& s) {
    RealT val;
    std::istringstream iss(s);
    iss >> val;
    if (iss.fail()) throw std::runtime_error("Failed to parse: " + s);
    return val;
}

template<typename T>
std::vector<Tensor3D<T>> load_vector_tensor(std::istream& in) {
    using RealT = typename T::value_type;
    Eigen::Index nBit;
    in >> nBit;
    std::vector<Tensor3D<T>> Xs;
    Xs.reserve(nBit);
    for (Eigen::Index t = 0; t < nBit; ++t) {
        std::string header;
        in >> header;
        if (header != "ARMA_CUB_TXT_FC016")
            throw std::runtime_error("Bad header");
        Eigen::Index r, c, s;
        in >> r >> c >> s;
        Tensor3D<T> X(r, c, s);
        for (Eigen::Index k = 0; k < X.n_slices; ++k)
            for (Eigen::Index i = 0; i < X.n_rows; ++i)
                for (Eigen::Index j = 0; j < X.n_cols; ++j) {
                    std::string token;
                    in >> token;
                    if (token.size() < 5) throw std::runtime_error("Bad complex token");
                    if (token.front() == '(') token.erase(token.begin());
                    if (token.back() == ')') token.pop_back();
                    auto comma = token.find(',');
                    if (comma == std::string::npos) throw std::runtime_error("Missing comma");
                    RealT re = parse_real<RealT>(token.substr(0, comma));
                    RealT im = parse_real<RealT>(token.substr(comma + 1));
                    X(i, j, k) = T(re, im);
                }
        Xs.push_back(std::move(X));
    }

    if constexpr (std::is_same_v<RealT, dd_128>) {
        // New dd_128 files append an exact trailer after the unchanged legacy
        // decimal representation. Old files simply reach EOF here. Loaders
        // instantiated for another RealT return before examining the trailer.
        std::string marker;
        if (in >> marker && marker == "XFQD_DD128_EXACT_V1") {
            std::size_t exact_core_count;
            if (!(in >> exact_core_count) || exact_core_count != Xs.size()) {
                throw std::runtime_error("Invalid dd_128 exact TT core count");
            }

            for (std::size_t t = 0; t < Xs.size(); ++t) {
                Eigen::Index r, c, s;
                if (!(in >> r >> c >> s)) {
                    throw std::runtime_error("Invalid dd_128 exact TT dimensions");
                }

                Tensor3D<T>& X = Xs[t];
                if (r != X.n_rows || c != X.n_cols || s != X.n_slices) {
                    throw std::runtime_error("dd_128 exact TT dimensions do not match legacy data");
                }

                for (Eigen::Index k = 0; k < X.n_slices; ++k)
                    for (Eigen::Index i = 0; i < X.n_rows; ++i)
                        for (Eigen::Index j = 0; j < X.n_cols; ++j) {
                            double re_hi, re_lo, im_hi, im_lo;
                            if (!(in >> re_hi >> re_lo >> im_hi >> im_lo)) {
                                throw std::runtime_error("Invalid dd_128 exact TT value");
                            }

                            RealT re(dd_real(re_hi, re_lo));
                            RealT im(dd_real(im_hi, im_lo));
                            X(i, j, k) = T(re, im);
                        }
            }
        }
    }

    return Xs;
}

template<typename T>
std::vector<Tensor3D<T>> load_vector_tensor(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) throw std::runtime_error("Cannot open file: " + filename);
    return load_vector_tensor<T>(file);
}

template<class T>
void save_Tensor3D_to_arma(std::ostream& out, const std::vector<Tensor3D<T>>& Xs) {
    using RealT = typename T::value_type;
    out << Xs.size() << "\n";
    for (std::size_t t = 0; t < Xs.size(); ++t) {
        out << "ARMA_CUB_TXT_FC016\n";
        const Tensor3D<T>& X = Xs[t];
        out << X.n_rows << " " << X.n_cols << " " << X.n_slices << "\n";
        out << std::scientific;
        out << std::setprecision(std::numeric_limits<RealT>::digits10 + 5);
        for (Eigen::Index k = 0; k < X.n_slices; ++k) {
            for (Eigen::Index i = 0; i < X.n_rows; ++i) {
                for (Eigen::Index j = 0; j < X.n_cols; ++j) {
                    const auto& z = X(i, j, k);
                    out << "(" << z.real() << "," << z.imag() << ") ";
                }
                out << "\n";
            }
        }
        out << "\n";
    }

    if constexpr (std::is_same_v<RealT, dd_128>) {
        // Dual representation: preserve the legacy decimal TT above, then add
        // the exact two-double representation for new dd_128-aware loaders.
        out << "XFQD_DD128_EXACT_V1\n";
        out << Xs.size() << "\n";
        out << std::scientific
            << std::setprecision(std::numeric_limits<double>::max_digits10);

        for (const Tensor3D<T>& X : Xs) {
            out << X.n_rows << " " << X.n_cols << " " << X.n_slices << "\n";
            for (Eigen::Index k = 0; k < X.n_slices; ++k) {
                for (Eigen::Index i = 0; i < X.n_rows; ++i) {
                    for (Eigen::Index j = 0; j < X.n_cols; ++j) {
                        const auto& z = X(i, j, k);
                        const RealT re = z.real();
                        const RealT im = z.imag();
                        out << re.x[0] << " " << re.x[1] << " "
                            << im.x[0] << " " << im.x[1] << " ";
                    }
                    out << "\n";
                }
            }
        }
    }
}

template<typename T>
void save_Tensor3D_to_arma(std::vector<Tensor3D<T>> cores, const std::string& filename) {
    std::ofstream file(filename);
    if (!file) throw std::runtime_error("Cannot open file");
    save_Tensor3D_to_arma(file, cores);
}

} // namespace xfac_quad
