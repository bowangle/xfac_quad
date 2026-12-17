#pragma once

#include <algorithm>
#include <complex>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>
#include <QTgrid-quad/grid.h>
#include <xfac_quad/xfac_quad.hpp>
#include <xfac_quad/tree/tensor_tree_ci.hpp>

#include "xf-qd-json.hpp"
#include "xf-qd-output.hpp"
#include "xf-qd-sampler.hpp"

namespace xfac_quad_runner {
namespace xf_qd_detail {

template<class Scalar, class Grid, class Settings, class CI>
class RunnerBase : public GridSampler<Scalar, Grid> {
    using Sampler = GridSampler<Scalar, Grid>;
    // TensorCI2's condition callback refers to its own address. Construct the
    // CI in its final location and never copy or move it during a session.
    std::unique_ptr<CI> active_;
    int initial_iteration_ = 0;
    bool verbose_ = true;

public:
    using Real = typename Eigen::NumTraits<Scalar>::Real;
    using Complex = std::complex<Real>;
    using TCI = CI;
    using typename Sampler::Point;
    using typename Sampler::CoordinateFunction;
    using typename Sampler::IdFunction;
    using Condition = std::function<bool(const Point&)>;
    using Logger = std::shared_ptr<spdlog::logger>;

    const Settings tci_param;
    const std::vector<int> l_d;
    const Logger logger;

    /// The reference is valid until the next successful prepare()/fit() or destruction.
    CI& tci() {
        if (!active_) throw std::logic_error("Call prepare() before accessing the TCI");
        return *active_;
    }
    const CI& tci() const {
        if (!active_) throw std::logic_error("Call prepare() before accessing the TCI");
        return *active_;
    }

    /// One iteration is a half sweep for TensorCI2, a full DFS sweep for TensorTreeCI.
    void iterate(int count = 1) {
        auto& ci = tci();
        if (count < 0) throw std::invalid_argument("Negative iteration count");
        for (int i = 0; i < count; ++i) {
            ci.iterate();
            if (logging() && !ci.pivotError.empty()) {
                // pivotError is a running maximum per rank, not a sweep residual.
                log("iteration " + std::to_string(ci.cIter - initial_iteration_) +
                    " |pivot error| (historical max at rank " +
                    std::to_string(ci.pivotError.size()) + ") = " + real_to_string(ci.pivotError.back()));
            }
        }
    }

protected:
    static int grid_width(const Grid& geometry) {
        if constexpr (requires { geometry.get_tensorLen(); }) return geometry.get_tensorLen();
        else return geometry.get_nBits();
    }

    RunnerBase(Grid geometry, Settings settings, CoordinateFunction coordinate,
               IdFunction sample, Logger sink)
        : Sampler(std::move(geometry), std::move(coordinate), std::move(sample),
                  settings.cache == CacheLevel::runner),
          tci_param(std::move(settings)), l_d(grid_width(this->grid), 2), logger(std::move(sink))
    {
        if (l_d.size() < 2) throw std::invalid_argument("TCI requires at least two grid bits");
        if (tci_param.nb_iter < 0 || tci_param.bondDim < 0 ||
            (!tci_param.fullPiv && tci_param.nRookIter <= 0) ||
            !qtgrid::detail::is_finite(tci_param.reltol) || tci_param.reltol < Real(0))
            throw std::invalid_argument("Invalid TCI iteration, rank or tolerance settings");
        if (!tci_param.pivot1.empty()) this->grid.id_to_coord(tci_param.pivot1);
    }

    bool logging() const { return logger || verbose_; }
    void log(const std::string& message) const {
        if (logger) logger->info(message);
        if (verbose_) std::cout << message << '\n';
    }

    // Both algorithms take the sampler, optional topology, dimensions and parameters.
    template<class Param, class... Topology>
    CI& initialize(const std::vector<Point>& additional, Condition cond, bool verbose,
                   Param param, const Topology&... topology) {
        std::vector<std::vector<int>> pivots;
        pivots.reserve(additional.size());
        for (const auto& x : additional) pivots.push_back(this->grid.coord_to_id(x));
        if (cond) {
            param.cond = [this, cond = std::move(cond)](const std::vector<int>& id) {
                return cond(this->grid.id_to_coord(id));
            };
        }
        param.useCachedFunction = tci_param.cache == CacheLevel::xfac;
        auto next = std::make_unique<CI>(this->function_id, topology..., l_d, std::move(param));
        // Even an empty list performs the initialization sweep used by legacy fit().
        next->addPivotsAllBonds(pivots);
        active_ = std::move(next);
        initial_iteration_ = active_->cIter;
        verbose_ = verbose;
        if (logging()) {
            log("========== FIT PARAMETERS ==========");
            log("bits = " + std::to_string(l_d.size()) + " | nb_iter = " + std::to_string(tci_param.nb_iter)
                + " | bondDim = " + std::to_string(tci_param.bondDim) + " | reltol = " + real_to_string(tci_param.reltol));
            log("pivot1 = " + vec_to_string(tci_param.pivot1) + " | cache = " + cache_name(tci_param.cache)
                + " | fullPiv = " + (tci_param.fullPiv ? "true" : "false")
                + " | nRookIter = " + std::to_string(tci_param.nRookIter));
            for (const auto& id : pivots) log("additional pivot = " + vec_to_string(id));
        }
        return *active_;
    }

    template<class Tensor>
    void save_tensor(const Tensor& tensor, const std::string& prefix, std::size_t rank) const {
        const auto path = prefix + ".tt";
        std::ofstream file(path);
        if (!file) throw std::runtime_error("Cannot open '" + path + "'");
        tensor.save(file);
        close_output(file, path);
        if (logging()) {
            log("Saved " + path + " | max bond dim: " + std::to_string(rank));
            log("Nb function call: " + std::to_string(this->counter.load()));
            log("Nb function cached call: " + std::to_string(this->counter_cached.load()));
        }
    }

    template<class Report>
    void report_error(const Report& error) const {
        if (!logging()) return;
        std::ostringstream os;
        os << std::scientific << std::setprecision(std::numeric_limits<Real>::max_digits10) << error;
        log(os.str());
    }
};

} // namespace xf_qd_detail

template<class Scalar, class Sint>
class TCI2_1D_Runner : public xf_qd_detail::RunnerBase<Scalar,
        qtgrid::QTGrid<typename Eigen::NumTraits<Scalar>::Real, Sint>,
        TCI2_1D_runner_param<Scalar>, xfac_quad::TensorCI2<Scalar>>,
        public xf_qd_detail::FValueIO<typename Eigen::NumTraits<Scalar>::Real> {
    using Grid = qtgrid::QTGrid<typename Eigen::NumTraits<Scalar>::Real, Sint>;
    using Settings = TCI2_1D_runner_param<Scalar>;
    using Base = xf_qd_detail::RunnerBase<Scalar, Grid, Settings, xfac_quad::TensorCI2<Scalar>>;

public:
    using typename Base::Real;
    using typename Base::Complex;
    using typename Base::CoordinateFunction;
    using typename Base::IdFunction;
    using typename Base::Logger;
    using typename Base::TCI;
    using Base::grid;
    using Base::tci_param;

    TCI2_1D_Runner(Grid geometry, Settings settings, CoordinateFunction coordinate, Logger sink = {})
        : TCI2_1D_Runner(std::move(geometry), std::move(settings), std::move(coordinate), {}, std::move(sink)) {}

    static TCI2_1D_Runner from_id(Grid geometry, Settings settings, IdFunction sample, Logger sink = {}) {
        return TCI2_1D_Runner(std::move(geometry), std::move(settings), {}, std::move(sample), std::move(sink));
    }

    static Complex to_complex(const Scalar& s) { return Complex(s); }
    static Scalar from_complex(const Complex& c) {
        if constexpr (Eigen::NumTraits<Scalar>::IsComplex) return c;
        else return c.real();
    }

    /// Start a fresh fit. The optional thread-safe predicate filters pivots, not evaluations.
    TCI& prepare(const std::vector<Real>& additional_pivot = {}, std::function<bool(Real)> cond = {},
                 bool verbose = true) {
        return this->initialize(additional_pivot, std::move(cond), verbose, tci_param.toTensorCI2Param());
    }

    /// Write a snapshot, return its error report, and leave the live CI untouched.
    TTErrorOnGrid<Real> finalize(const std::string& file_prefix = "", bool do_save = false,
                                 int nb_point_res = 1000, const std::vector<Real>& E_discontinuity = {},
                                 CoordinateFunction left_limit = {}) {
        const auto& tt = this->tci().tt;
        validate_output(nb_point_res, E_discontinuity);
        if (!E_discontinuity.empty()) {
            std::vector<Complex> values;
            values.reserve(E_discontinuity.size());
            const auto& sample = left_limit ? left_limit : this->function_x;
            for (const auto& x : E_discontinuity) values.push_back(to_complex(sample(x)));
            this->save_to_json(file_prefix + "_f_values.json", to_complex(this->function_x(grid.get_b())),
                               E_discontinuity, values);
        }
        if constexpr (Eigen::NumTraits<Scalar>::IsComplex) {
            return finish(tt, file_prefix, do_save, nb_point_res, !E_discontinuity.empty());
        } else {
            // Legacy .tt files and the error evaluator both use complex cores.
            xfac_quad::TensorTrain<Complex> converted;
            converted.M.reserve(tt.M.size());
            for (const auto& core : tt.M) {
                auto& dest = converted.M.emplace_back(core.n_rows, core.n_cols, core.n_slices);
                std::transform(core.data.begin(), core.data.end(), dest.data.begin(), to_complex);
            }
            return finish(converted, file_prefix, do_save, nb_point_res, !E_discontinuity.empty());
        }
    }

    void fit(const std::vector<Real>& additional_pivot, bool verbose = true, bool do_save = false,
             const std::string& file_prefix = "", int nb_point_res = 1000,
             const std::vector<Real>& E_discontinuity = {}, CoordinateFunction left_limit = {},
             std::function<bool(Real)> cond = {}) {
        validate_output(nb_point_res, E_discontinuity);
        prepare(additional_pivot, std::move(cond), verbose);
        this->iterate(tci_param.nb_iter);
        finalize(file_prefix, do_save, nb_point_res, E_discontinuity, std::move(left_limit));
    }

private:
    TCI2_1D_Runner(Grid geometry, Settings settings, CoordinateFunction coordinate, IdFunction sample, Logger sink)
        : Base(std::move(geometry), std::move(settings), std::move(coordinate), std::move(sample),
               std::move(sink)) {
        if (grid.get_nBits() != tci_param.nBit)
            throw std::invalid_argument("TCI2_1D_Runner: grid width and nBit must agree");
    }

    void validate_output(int count, const std::vector<Real>& points) const {
        xf_qd_detail::check_sample_count(count);
        if (!points.empty() && !this->function_x)
            throw std::invalid_argument("Discontinuity metadata requires a coordinate callback for f(b)");
    }

    TTErrorOnGrid<Real> finish(const xfac_quad::TensorTrain<Complex>& tt, const std::string& prefix,
                                bool do_save, int count, bool has_discontinuities) {
        std::size_t rank = 0;
        for (const auto& core : tt.M) rank = std::max(rank, static_cast<std::size_t>(core.n_slices));
        this->save_tensor(tt, prefix, rank);
        // Only retire an earlier snapshot's metadata after replacing its tensor.
        if (!has_discontinuities) {
            const auto path = prefix + "_f_values.json";
            if (std::filesystem::is_regular_file(path)) std::filesystem::remove(path);
        }
        auto error = error_TT_on_grid_point<Real, Sint>(tt, [this](std::vector<int> id) {
            return to_complex(this->function_id(std::move(id)));
        }, grid, count);
        this->report_error(error);
        if (do_save) {
            save_TTErrorOnGrid(error, prefix + "_error.dat");
            grid.save_json(prefix);
        }
        return error;
    }
};

template<class Scalar, class Sint>
class TTCI_runner : public xf_qd_detail::RunnerBase<Scalar,
        qtgrid::MultQTGrid<typename Eigen::NumTraits<Scalar>::Real, Sint>,
        ttci_runner_param<Scalar>, xfac_quad::TensorTreeCI<Scalar>> {
    using Grid = qtgrid::MultQTGrid<typename Eigen::NumTraits<Scalar>::Real, Sint>;
    using Settings = ttci_runner_param<Scalar>;
    using Base = xf_qd_detail::RunnerBase<Scalar, Grid, Settings, xfac_quad::TensorTreeCI<Scalar>>;

public:
    using typename Base::Real;
    using typename Base::CoordinateFunction;
    using typename Base::IdFunction;
    using typename Base::Logger;
    using typename Base::TCI;
    using Base::tci_param;
    const Grid& mgrid = this->grid;
    const xfac_quad::TopologyTree tree;

    TTCI_runner(Grid geometry, xfac_quad::TopologyTree topology, Settings settings,
                CoordinateFunction coordinate, Logger sink = {})
        : TTCI_runner(std::move(geometry), std::move(topology), std::move(settings),
                      std::move(coordinate), {}, std::move(sink)) {}

    static TTCI_runner from_id(Grid geometry, xfac_quad::TopologyTree topology, Settings settings,
                               IdFunction sample, Logger sink = {}) {
        return TTCI_runner(std::move(geometry), std::move(topology), std::move(settings),
                           {}, std::move(sample), std::move(sink));
    }

    TCI& prepare(const std::vector<std::vector<Real>>& additional_pivot = {},
                 typename Base::Condition cond = {}, bool verbose = true) {
        xfac_quad::TensorTreeCIParam<Scalar> param;
        param.bondDim = tci_param.bondDim;
        param.reltol = tci_param.reltol;
        param.pivot1 = tci_param.pivot1;
        param.fullPiv = tci_param.fullPiv;
        param.nRookIter = tci_param.nRookIter;
        return this->initialize(additional_pivot, std::move(cond), verbose, std::move(param), tree);
    }

    TTreeErrorOnGrid<Real> finalize(const std::string& file_prefix = "", bool do_save = false,
                                    int nb_point_res = 1000) {
        const auto& ci = this->tci();
        xf_qd_detail::check_sample_count(nb_point_res);
        std::size_t rank = 0;
        for (const auto& entry : ci.Iset) rank = std::max(rank, entry.second.size());
        this->save_tensor(ci.tt, file_prefix, rank);
        auto error = error_TTree_on_grid_point(ci.tt, this->function_id, mgrid, nb_point_res);
        this->report_error(error);
        if (do_save) {
            save_TTreeErrorOnGrid(error, file_prefix + "_error.dat");
            mgrid.save_json(file_prefix);
        }
        return error;
    }

    void fit(const std::vector<std::vector<Real>>& additional_pivot, bool verbose = true,
             bool do_save = false, const std::string& file_prefix = "", int nb_point_res = 1000,
             typename Base::Condition cond = {}) {
        xf_qd_detail::check_sample_count(nb_point_res);
        prepare(additional_pivot, std::move(cond), verbose);
        this->iterate(tci_param.nb_iter);
        finalize(file_prefix, do_save, nb_point_res);
    }

private:
    TTCI_runner(Grid geometry, xfac_quad::TopologyTree topology, Settings settings,
                CoordinateFunction coordinate, IdFunction sample, Logger sink)
        : Base(std::move(geometry), std::move(settings), std::move(coordinate), std::move(sample),
               std::move(sink)), tree(std::move(topology)) {
        if (tree.nodes.size() != this->l_d.size())
            throw std::invalid_argument("TTCI_runner: tree physical node count must match the grid tensor length");
    }
};

} // namespace xfac_quad_runner
