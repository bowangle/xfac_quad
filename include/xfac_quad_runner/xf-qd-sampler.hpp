#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xfac_quad_runner::xf_qd_detail {

// Own the grid and the original callback once. Copies of function_id used by
// the CI and the error report share the same counters and optional cache.
template<class Scalar, class Grid>
class GridSampler {
public:
    using Id = std::vector<int>;
    using Point = decltype(std::declval<const Grid&>().id_to_coord(std::declval<const Id&>()));
    using IdFunction = std::function<Scalar(const Id&)>;
    using CoordinateFunction = std::function<Scalar(Point)>;

    const Grid grid;
    const CoordinateFunction function_x;
    std::atomic<int> counter{0}, counter_cached{0};

private:
    const IdFunction id_callback;

public:
    const std::function<Scalar(Id)> function_id;

    GridSampler(Grid geometry, CoordinateFunction coordinate, IdFunction sample, bool cache)
        : grid(std::move(geometry)), function_x(std::move(coordinate)),
          id_callback(std::move(sample)), function_id(resolve_function(cache))
    {
        if (!function_x && !id_callback) throw std::invalid_argument("Empty sampling callback");
    }

    // Sampling closures and the active CI refer to this object.
    GridSampler(const GridSampler&) = delete;
    GridSampler& operator=(const GridSampler&) = delete;
    GridSampler(GridSampler&&) = delete;
    GridSampler& operator=(GridSampler&&) = delete;

    IdFunction func_to_grid() {
        if (id_callback) {
            return [this](const Id& id) {
                counter.fetch_add(1, std::memory_order_relaxed);
                return id_callback(id);
            };
        }
        return [this](const Id& id) {
            counter.fetch_add(1, std::memory_order_relaxed);
            return function_x(grid.id_to_coord(id));
        };
    }

    struct MultiIndexHash {
        std::size_t operator()(const Id& id) const noexcept {
            std::size_t seed = id.size();
            for (int bit : id)
                seed ^= static_cast<std::size_t>(bit) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
            return seed;
        }
    };

    static constexpr std::size_t kNShards = 64;
    struct alignas(64) CacheShard {
        std::shared_mutex mtx;
        std::unordered_map<Id, Scalar, MultiIndexHash> map;
    };

    IdFunction make_cached_function(IdFunction f) {
        auto shards = std::make_shared<std::array<CacheShard, kNShards>>();
        return [this, f = std::move(f), shards](const Id& id) -> Scalar {
            auto& shard = (*shards)[MultiIndexHash{}(id) % kNShards];
            {
                std::shared_lock lock(shard.mtx);
                auto it = shard.map.find(id);
                if (it != shard.map.end()) {
                    counter_cached.fetch_add(1, std::memory_order_relaxed);
                    return it->second;
                }
            }
            // Never hold a lock across user code. Concurrent misses may duplicate
            // evaluations of the pure callback; the first writer wins.
            Scalar value = f(id);
            std::unique_lock lock(shard.mtx);
            return shard.map.emplace(id, value).first->second;
        };
    }

    IdFunction resolve_function(bool cache) {
        return cache ? make_cached_function(func_to_grid()) : func_to_grid();
    }
};

} // namespace xfac_quad_runner::xf_qd_detail
