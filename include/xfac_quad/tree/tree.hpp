#pragma once

#include <algorithm>
#include <fstream>
#include <iostream>
#include <queue>
#include <iterator>
#include <vector>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include "xfac_quad/index_set.h"
#include "xfac_quad/tree/branch.hpp"
#include <map>
#include <set>

namespace xfac_quad {

class TopologyTree {
public:
    int root = 0;                         // default root position
    std::set<int> nodes;                  // only the physical nodes appear in this set
    std::map<int, IndexSet<int> > neigh;  // mapping from a node index to a set of its neighbors and their respective ordering
    std::optional<std::vector<Branch>> branches; // optional ordered paths, one per continuous variable

    TopologyTree(){}
    TopologyTree(int root_) : root{root_} {}

    std::size_t size() const { return neigh.size(); }

    /// Print node IDs and orthogonal bonds; a trailing '-' marks a physical leg.
    /// Tucker branches hang downward in metadata order, with compact spacing.
    /// Other trees use a downward layout rooted at root. Dummy legs are omitted.
    /// Optional physical_labels[node] is printed after that node's leg stub.
    /// A nonempty list must cover every physical node ID; other entries are ignored.
    void print(std::ostream& out = std::cout,
               const std::vector<std::string>& physical_labels = {}) const;

    void print(const std::vector<std::string>& physical_labels,
               std::ostream& out = std::cout) const
    {
        print(out, physical_labels);
    }

    void addEdge(int from, int to)
    {
        if (from==to) throw std::invalid_argument("Tree::addEdge wrong node indices");
        neigh[from].push_back(to);
        neigh[to].push_back(from);
    }

    /// split tree at the connecting edge between node0 and node1 and return the nodes of the two subtrees
    /// by default, only the physical nodes (which are not in nodes) are returned
    std::pair<std::set<int>, std::set<int>> split(int node0, int node1, bool physical_only=true) const
    {
        if (!(neigh.at(node0).to_int().find(node1) != neigh.at(node0).to_int().end()))
            throw std::invalid_argument("Tree::split node0 and node1 are not neighbors");
        if (node0 == node1) throw std::invalid_argument("Tree::split: wrong node indices");
        std::set<int> s0, s1;
        s0.insert(node0);
        s1.insert(node1);
        for (auto [from, to] : rootToLeaves(node0)) {
            if (s0.contains(from) && to != node1) s0.insert(to);
            if (s0.contains(to) && from != node1) s0.insert(from);
            if (s1.contains(from) && to != node0) s1.insert(to);
            if (s1.contains(to) && from != node0) s1.insert(from);
        };
        if (physical_only){
            // Take the intersection between s0 and resp. s1
            // and the set of phyiscal nodes, to remove the artificial nodes
            std::set<int> s0p, s1p;
            std::set_intersection(s0.begin(), s0.end(), nodes.begin(), nodes.end(), std::inserter(s0p, s0p.begin()));
            std::set_intersection(s1.begin(), s1.end(), nodes.begin(), nodes.end(), std::inserter(s1p, s1p.begin()));
            return std::make_pair(s0p, s1p);
        }
        return std::make_pair(s0, s1);
    }

    /// split tree at the connecting edge between node *from* and node *to* and return the two resulting subtrees
    std::pair<TopologyTree, TopologyTree> splitTree(int from, int to) const {
        TopologyTree t0, t1;
        auto [s0, s1] = split(from, to, false);
        for (auto node : s0) {
            if (nodes.find(node) != nodes.end()) t0.nodes.insert(node);
            t0.neigh.insert({node, neigh.at(node)});
        };
        for (auto node : s1) {
            if (nodes.find(node) != nodes.end()) t1.nodes.insert(node);
            t1.neigh.insert({node, neigh.at(node)});
        };
        // attribute the original root node to either t0 or t1 such that it has the same place as before.
        // for the other tree use either the *from* or the *to* node as root.
        if (s0.find(root) != s0.end()){
            t0.root = root;
        } else {
            t0.root = from;
        }
        if (s1.find(root) != s1.end()){
            t1.root = root;
        } else {
            t1.root = to;
        }
        // remove the *from* and *to* node from the trees.
        // if dangling elements and reordering might happen, replace the former nodes *from* and *two* by a special value *dummy_node*
        if (t0.neigh.at(from).pos(to) != std::ssize(t0.neigh.at(from)) - 1){
            t0.neigh.at(from).replace(to, dummy_node);
        } else {
            t0.neigh.at(from).remove(to);
        }
        if (t1.neigh.at(to).pos(from) != std::ssize(t1.neigh.at(to)) - 1){
            t1.neigh.at(to).replace(from, dummy_node);
        } else {
            t1.neigh.at(to).remove(from);
        }
        return std::make_pair(t0, t1);
    }

    /// return a vector of leaf nodes, element ordering not guaranteed
    vector<int> leaves() const
    {
        vector<int> out;
        for (auto& [node, neighbors] : neigh) {
            int count = 0;
            for (int n : neighbors.from_int())
                if (n != dummy_node) count++;
            if (count < 2) out.push_back(node);
        }
        return out;
    }

    /// return pair of nodes {from,to} with ordering: root -> leaves
    std::vector<std::pair<int,int>> rootToLeaves() const {return rootToLeaves(root);};
    std::vector<std::pair<int,int>> rootToLeaves(int root_id) const
    // this method climbes partly back to root in order to reach one leaf from the other
    {
        std::vector<int> path;
        walk_depth_first(path,root_id);
        std::vector<std::pair<int,int>> out;
        for (std::size_t i = 0; i + 1 < path.size(); i++)
            out.push_back({path[i],path[i+1]});
        return out;
    }

    /// return pair of nodes {from,to} with ordering: leaves -> root
    std::vector<std::pair<int,int>> leavesToRoot() const {return leavesToRoot(root);};
    std::vector<std::pair<int,int>> leavesToRoot(int root_id) const
    {
        std::vector<std::pair<int,int>> out;
        leaves_to_root(out,root_id);
        return out;
    }

    void save(std::ostream &out) const
    {
        // Keep the legacy format unchanged when branch metadata is absent.
        if (branches)
            out << "XFAC_QUAD_TREE_V2\n";
        out<<root<<std::endl;
        out<<nodes.size()<<std::endl;
        for (const auto& n:nodes) out<<" "<<n;
        out<<std::endl;
        out<<neigh.size()<<std::endl;
        for(auto& [node,nSet]:neigh) {
            out<<" "<<node<<" "<<nSet.size();
            for(auto n2:nSet.from_int())
                out<<" "<<n2;
            out<<std::endl;
        }
        if (branches) {
            out << branches->size() << '\n';
            for (const auto& branch : *branches) {
                out << branch.attachment << ' ' << branch.nodes.size();
                for (int node : branch.nodes)
                    out << ' ' << node;
                out << '\n';
            }
        }
    }

    void save(std::string fileName) const { std::ofstream out(fileName); save(out); }

    static TopologyTree load(std::ifstream& in)
    {
        TopologyTree tree;
        in >> std::ws;
        const bool has_branches = in.peek() == 'X';
        if (has_branches) {
            std::string header;
            in >> header;
            if (header != "XFAC_QUAD_TREE_V2")
                throw std::runtime_error("TopologyTree::load: unsupported format");
        }

        int L = 0, L1 = 0, node = 0, node1 = 0;
        if (!(in >> tree.root >> L) || L < 0)
            throw std::runtime_error("TopologyTree::load: invalid physical-node count");
        for (int i = 0; i < L; ++i) {
            if (!(in >> node))
                throw std::runtime_error("TopologyTree::load: invalid physical node");
            tree.nodes.insert(node);
        }
        if (!(in >> L) || L < 0)
            throw std::runtime_error("TopologyTree::load: invalid node count");
        for (int i = 0; i < L; ++i) {
            if (!(in >> node >> L1) || L1 < 0)
                throw std::runtime_error("TopologyTree::load: invalid neighbor count");
            // Retain isolated nodes, whose neighbor lists are empty.
            auto& neighbors = tree.neigh[node];
            for (int j = 0; j < L1; ++j) {
                if (!(in >> node1))
                    throw std::runtime_error("TopologyTree::load: invalid neighbor");
                neighbors.push_back(node1);
            }
        }
        if (has_branches) {
            int count = 0;
            if (!(in >> count) || count < 0)
                throw std::runtime_error("TopologyTree::load: invalid branch count");
            tree.branches.emplace();
            for (int i = 0; i < count; ++i) {
                Branch branch;
                int size = 0;
                if (!(in >> branch.attachment >> size) || size < 0)
                    throw std::runtime_error("TopologyTree::load: invalid branch");
                for (int j = 0; j < size; ++j) {
                    if (!(in >> node))
                        throw std::runtime_error("TopologyTree::load: invalid branch node");
                    branch.nodes.push_back(node);
                }
                tree.branches->push_back(std::move(branch));
            }
        }
        return tree;
    }

    static TopologyTree load(std::string fileName)
    {
        std::ifstream in(fileName);
        if (in.fail()) throw std::runtime_error("TensorTrain::load fails to load file: " + fileName);
        return load(in);
    }

private:

    void walk_depth_first(std::vector<int>& path, int nodeid, int parent=dummy_node) const
    {
        path.push_back(nodeid);
        for ( auto n: this -> neigh.at(nodeid).from_int() )
            if (n!=parent && n!=dummy_node) walk_depth_first(path, n, nodeid);
        if (parent!=dummy_node) path.push_back(parent);
    }

    void leaves_to_root(std::vector<std::pair<int,int>>& path, int nodeid, int parent=dummy_node) const
    {
        for ( auto n: this -> neigh.at(nodeid).from_int() )
            if (n!=parent && n!=dummy_node) leaves_to_root(path, n, nodeid);
        if (parent!=dummy_node) path.push_back({nodeid,parent});
    }
    static constexpr int dummy_node = -1; // special value used internally, do not attribute a node to this value
};

inline void TopologyTree::print(std::ostream& out,
                                const std::vector<std::string>& physical_labels) const
{
    if (neigh.empty() && nodes.empty()) {
        out << "(empty tree)\n";
        return;
    }
    if (!neigh.contains(root) || neigh.contains(dummy_node))
        throw std::invalid_argument("TopologyTree::print: invalid root or node ID");
    for (int node : nodes) {
        if (!neigh.contains(node))
            throw std::invalid_argument("TopologyTree::print: missing physical node");
        if (!physical_labels.empty()) {
            if (node < 0 || static_cast<std::size_t>(node) >= physical_labels.size())
                throw std::invalid_argument("TopologyTree::print: labels must cover every physical node ID");
            if (physical_labels.at(node).find_first_of("\r\n\t") != std::string::npos)
                throw std::invalid_argument("TopologyTree::print: physical labels must not contain line breaks or tabs");
        }
    }
    const auto label = [&](int node) {
        auto text = std::to_string(node);
        if (nodes.contains(node)) {
            text += '-';
            if (!physical_labels.empty()) text += physical_labels.at(node);
        }
        return text;
    };

    // Validate and orient the graph without recursing or following dummy legs.
    std::vector<int> order{root};
    std::map<int, int> parent{{root, dummy_node}};
    std::map<int, std::vector<int>> children;
    std::map<int, std::size_t> depth{{root, 0}};
    std::size_t pitch = 0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const int node = order[i];
        pitch = std::max(pitch, std::max(std::to_string(node).size() + 3,
                                         label(node).size() + 2));
        for (int neighbor : neigh.at(node).from_int()) {
            if (neighbor == dummy_node) continue;
            if (!neigh.contains(neighbor) || !neigh.at(neighbor).to_int().contains(node))
                throw std::invalid_argument("TopologyTree::print: asymmetric or undefined bond");
            if (neighbor == parent.at(node)) continue;
            if (!parent.emplace(neighbor, node).second)
                throw std::invalid_argument("TopologyTree::print: graph contains a cycle");
            children[node].push_back(neighbor);
            depth[neighbor] = depth.at(node) + 1;
            order.push_back(neighbor);
        }
    }
    if (order.size() != neigh.size())
        throw std::invalid_argument("TopologyTree::print: graph is disconnected");

    // Leave two spaces after the widest node ID, physical-leg stub, and optional label.
    std::vector<std::string> canvas;
    const auto put = [&](std::size_t row, std::size_t column, const std::string& text) {
        if (canvas.size() <= row) canvas.resize(row + 1);
        auto& line = canvas[row];
        if (line.size() < column + text.size()) line.resize(column + text.size(), ' ');
        line.replace(column, text.size(), text);
    };
    const auto draw_branches = [&]() {
        if (!branches || branches->empty()) return false;
        std::set<int> covered;
        for (const auto& branch : *branches) {
            if (branch.nodes.empty()) return false;
            for (std::size_t k = 0; k < branch.nodes.size(); ++k) {
                const int node = branch.nodes[k];
                if (!nodes.contains(node) || !covered.insert(node).second) return false;
                std::set<int> expected, actual;
                if (k > 0) expected.insert(branch.nodes[k - 1]);
                const int next = k + 1 < branch.nodes.size() ? branch.nodes[k + 1] : branch.attachment;
                if (next != dummy_node) expected.insert(next);
                for (int neighbor : neigh.at(node).from_int())
                    if (neighbor != dummy_node) actual.insert(neighbor);
                if (actual != expected) return false;
            }
        }
        if (covered != nodes) return false;

        const auto count = branches->size();
        std::vector<int> spine;
        std::vector<std::size_t> first, last;
        std::set<int> attachments;
        if (neigh.size() == nodes.size()) {
            if (count == 1) {
                if (branches->front().attachment != dummy_node) return false;
            } else if (count == 2) {
                if (branches->at(0).attachment != branches->at(1).nodes.back() ||
                    branches->at(1).attachment != branches->at(0).nodes.back()) return false;
            } else {
                return false;
            }
        } else {
            // Recognize a junction spine with contiguous groups of attached branches.
            // If metadata describes another topology, use the generic layout instead.
            for (std::size_t i = 0; i < count; ++i) {
                const int attachment = branches->at(i).attachment;
                if (attachment == dummy_node || nodes.contains(attachment)) return false;
                if (spine.empty() || spine.back() != attachment) {
                    if (!attachments.insert(attachment).second) return false;
                    if (!spine.empty() && !neigh.at(spine.back()).to_int().contains(attachment))
                        return false;
                    spine.push_back(attachment);
                    first.push_back(i);
                    last.push_back(i);
                } else {
                    last.back() = i;
                }
            }
            if (spine.size() != neigh.size() - nodes.size()) return false;
            for (std::size_t i = 0; i < spine.size(); ++i) {
                const auto degree = last[i] - first[i] + 1 + (i > 0) + (i + 1 < spine.size());
                if (degree > 3) return false;
            }
        }

        const bool single_chain = count == 1 && spine.empty();
        if (!single_chain) {
            put(0, 0, std::string((count - 1) * pitch + 1, '-'));
            for (std::size_t i = 0; i < spine.size(); ++i) {
                const auto column = spine.size() == 1 ? (count - 1) / 2
                    : i == 0 ? last[i] : first[i];
                put(0, column * pitch, label(spine[i]));
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            const auto& path = branches->at(i).nodes;
            const std::size_t start = single_chain ? 0 : 2;
            if (!single_chain) put(1, i * pitch, "|");
            for (std::size_t k = 0; k < path.size(); ++k) {
                put(start + 2 * k, i * pitch, label(path[path.size() - 1 - k]));
                if (k + 1 < path.size()) put(start + 2 * k + 1, i * pitch, "|");
            }
        }
        return true;
    };

    if (!draw_branches()) {
        // Reserve disjoint leaf-column intervals for subtrees, then center parents.
        std::map<int, std::size_t> width, left, column;
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            std::size_t leaves = 0;
            for (int child : children[*it]) leaves += width.at(child);
            width[*it] = std::max<std::size_t>(1, leaves);
        }
        left[root] = 0;
        for (int node : order) {
            column[node] = left.at(node) * pitch + (width.at(node) - 1) * pitch / 2;
            auto next = left.at(node);
            for (int child : children[node]) {
                left[child] = next;
                next += width.at(child);
            }
        }
        for (int node : order) {
            const auto row = 3 * depth.at(node);
            put(row, column.at(node), label(node));
            const auto& descendants = children[node];
            if (descendants.empty()) continue;
            put(row + 1, column.at(node), "|");
            if (descendants.size() == 1) {
                put(row + 2, column.at(node), "|");
            } else {
                const auto begin = column.at(descendants.front());
                const auto end = column.at(descendants.back());
                put(row + 2, begin, std::string(end - begin + 1, '-'));
            }
        }
    }

    for (const auto& line : canvas) {
        const auto end = line.find_last_not_of(' ');
        if (end != std::string::npos) out << line.substr(0, end + 1);
        out << '\n';
    }
}

inline TopologyTree makeTuckerTree(int dim, int nBit){
    /// Return a Tucker tree with one contiguous physical-node block per variable.
    // Variable i, bit k (least-significant first), belongs to node i*nBit + k.
    // This matches MultQTGrid with nBit bits per variable: grid bits can be
    // passed directly to TensorTree::eval and TTCI_runner without permutation.
    // Branch i records these nodes from the leaf toward its attachment.
    // Physical IDs are 0 .. dim*nBit-1; max(dim-2, 0) artificial nodes follow.
    // Unlike the original xfac grid, MultQTGrid groups rather than interleaves bits.
    // In the diagrams below, x denotes artificial nodes and o physical nodes.

    TopologyTree tree;

    if (dim < 1) throw std::invalid_argument("makeTuckerTree: requires dim > 0");
    if (nBit < 1) throw std::invalid_argument("makeTuckerTree: requires nBit > 0");

    if (dim == 1) {
        //  special case with only physical nodes, similar to the linear tensor train.
        //   o 0 ---  o 1 ---  o 2 --- . . . --- o (nBit - 1)

        // horizontal connections between physical nodes
        for(int i=0; i<nBit - 1; i++)
            tree.addEdge(i, i + 1);

        // Set physical nodes, including adjacency for the isolated one-site case.
        for(int i=0; i<nBit; i++) {
            tree.nodes.insert(i);
            tree.neigh[i];
        }

    } else if (dim == 2) {
        // Special case with only physical nodes:
        //   o 0 ------ o 1 -------- . . . --- o (nBit - 1)
        //                                   |
        //   o nBit --- o (nBit+1) -- . . . --- o (2*nBit - 1)

        // Horizontal connections within each variable's contiguous bit block.
        for(int i=0; i<dim; i++)
            for(int j=0; j<nBit-1; j++)
                tree.addEdge(i * nBit + j, i * nBit + j + 1);

        // Connect the two branch endpoints.
        tree.addEdge(nBit - 1, 2 * nBit - 1);

        // set physical nodes
        for(int i=0; i<2 * nBit; i++)
            tree.nodes.insert(i);

    } else {
        // General case, dim = 4 and nBit = 2:
        //
        //          8 -------- 9
        //         / \        / \  (branch attachments)
        //        1   3      5   7
        //        |   |      |   |
        //        0   2      4   6

        // Vertical connections within each variable's contiguous bit block.
        for(int i=0; i<dim; i++)
            for(int j=0; j<nBit-1; j++)
                tree.addEdge(i * nBit + j, i * nBit + j + 1);

        // Attach interior branch endpoints to their artificial nodes.
        for(int i=1; i<dim - 1; i++)
            tree.addEdge((i + 1) * nBit - 1, dim * nBit + i - 1);

        // Attach the first and last branch endpoints.
        tree.addEdge(nBit - 1, dim * nBit);
        tree.addEdge(dim * nBit - 1, (nBit + 1) * dim - 3);

        // horizontal connection between artificial nodes
        for(int i=dim * nBit; i<dim * (nBit + 1) - 3; i++)
            tree.addEdge(i, i + 1);

        // set physical nodes
        for(int i=0; i<dim * nBit; i++)
            tree.nodes.insert(i);
    }
    // Variable i follows i*nBit, i*nBit+1, ... , (i+1)*nBit-1.
    tree.branches.emplace(dim);
    for (int i = 0; i < dim; ++i) {
        auto& branch = tree.branches->at(i);
        branch.nodes.reserve(nBit);
        for (int bit = 0; bit < nBit; ++bit)
            branch.nodes.push_back(i * nBit + bit);

        // The final node has at most one neighbor outside this variable's path.
        // For dim == 2 it belongs to the other branch; for dim == 1 it is absent.
        const auto endpoint = tree.neigh.find(branch.nodes.back());
        if (endpoint != tree.neigh.end())
            for (int neighbor : endpoint->second.from_int())
                if (neighbor != -1 && (nBit == 1 || neighbor != branch.nodes[nBit - 2]))
                    branch.attachment = neighbor;
    }
    return tree;
}

//---  function for tree validation

/// True if every node in neigh is reachable from the first node (Breadth-First Search  BFS).
inline bool isConnected(TopologyTree const& tree)
{
    if (tree.neigh.empty()) return true;
    std::set<int> visited;
    std::queue<int> q;
    int start = tree.neigh.begin()->first;
    q.push(start); visited.insert(start);
    while (!q.empty()) {
        int cur = q.front(); q.pop();
        for (int nb : tree.neigh.at(cur).from_int())
            if (!visited.count(nb)) { visited.insert(nb); q.push(nb); }
    }
    return visited.size() == tree.neigh.size();
}

/// True if neigh contains no cycle (BFS back-edge detection).
inline bool isTree(TopologyTree const& tree)
{
    if (tree.neigh.empty()) return true;
    std::map<int,int> parent;
    std::set<int> visited;
    std::queue<int> q;
    int start = tree.neigh.begin()->first;
    parent[start] = -1; q.push(start); visited.insert(start);
    while (!q.empty()) {
        int cur = q.front(); q.pop();
        for (int nb : tree.neigh.at(cur).from_int()) {
            if (!visited.count(nb)) { visited.insert(nb); parent[nb] = cur; q.push(nb); }
            else if (nb != parent[cur]) return false;
        }
    }
    return true;
}

/// True if every physical node in nodes appears as a key in neigh.
inline bool areNodesInNeigh(TopologyTree const& tree)
{
    for (int node : tree.nodes)
        if (!tree.neigh.count(node)) return false;
    return true;
}

/// True if root is a key in neigh.
inline bool isRootInNeigh(TopologyTree const& tree)
{
    return tree.neigh.count(tree.root) > 0;
}

/// True if every neighbor listed in neigh is itself a key in neigh (ignoring dummy nodes).
inline bool areNeighborsDefined(TopologyTree const& tree)
{
    for (auto& [node, neighbors] : tree.neigh)
        for (int nb : neighbors.from_int())
            if (nb != -1 && !tree.neigh.count(nb)) return false;
    return true;
}

/// True if for every neighbor B of A, A is also a neighbor of B (ignoring dummy nodes).
inline bool areEdgesSymmetric(TopologyTree const& tree)
{
    for (auto& [node, neighbors] : tree.neigh)
        for (int nb : neighbors.from_int())
            if (nb != -1 && !tree.neigh.at(nb).to_int().count(node)) return false;
    return true;
}

/// Validates all structural invariants of the tree, reporting failures if verbose=true.
/// Returns true only if all checks pass. areNeighborsDefined is checked first since
/// other checks may throw if it fails.
inline bool isValid(TopologyTree const& tree, bool verbose = false)
{
    bool valid = true;

    auto check = [&](bool result, std::string const& name) {
        if (!result) {
            if (verbose) std::cout << "isValid: failed " << name << "\n";
            valid = false;
        }
        return result;
    };

    // check first: other BFS checks may throw if neighbors are undefined
    if (!check(areNeighborsDefined(tree), "areNeighborsDefined")) return false;

    check(areEdgesSymmetric(tree),        "areEdgesSymmetric");
    check(isConnected(tree),              "isConnected");
    check(isTree(tree),                   "isTree");
    check(areNodesInNeigh(tree),          "areNodesInNeigh");
    check(isRootInNeigh(tree),            "isRootInNeigh");

    return valid;
}

}