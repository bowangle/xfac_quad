#pragma once

#include <vector>

namespace xfac_quad {

/// An ordered chain: consecutive entries must be directly connected in the tree.
/// Node IDs need not be consecutive. The attachment is excluded from nodes.
struct Branch {
    std::vector<int> nodes; ///< Ordered from the leaf toward the attachment.
    int attachment = -1;   ///< Neighbor beyond nodes.back(), or -1 if absent.
};

} // namespace xfac_quad
