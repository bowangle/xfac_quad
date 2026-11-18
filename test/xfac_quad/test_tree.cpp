#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include "xfac_quad/tree/tree.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

using xfac_quad::TopologyTree;
using xfac_quad::areEdgesSymmetric;
using xfac_quad::areNeighborsDefined;
using xfac_quad::areNodesInNeigh;
using xfac_quad::isConnected;
using xfac_quad::isRootInNeigh;
using xfac_quad::isTree;
using xfac_quad::isValid;

namespace {

struct TemporaryTopologyFile {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("xfac_quad_topology_" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()) + ".txt");

    ~TemporaryTopologyFile() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    void write(const std::string& text) const {
        std::ofstream out(path);
        REQUIRE(out.good());
        out << text;
        REQUIRE(out.good());
    }
};

void require_same_topology(const TopologyTree& actual, const TopologyTree& expected)
{
    REQUIRE(actual.root == expected.root);
    REQUIRE(actual.nodes == expected.nodes);
    REQUIRE(actual.neigh == expected.neigh);
    REQUIRE(actual.branches.has_value() == expected.branches.has_value());
    if (expected.branches) {
        REQUIRE(actual.branches->size() == expected.branches->size());
        for (std::size_t i = 0; i < expected.branches->size(); ++i) {
            REQUIRE(actual.branches->at(i).nodes == expected.branches->at(i).nodes);
            REQUIRE(actual.branches->at(i).attachment == expected.branches->at(i).attachment);
        }
    }
}

} // namespace

TEST_CASE("TopologyTree construction", "[tree][construction]")
{
    SECTION("default tree is empty with root zero")
    {
        const TopologyTree tree;

        REQUIRE(tree.root == 0);
        REQUIRE(tree.size() == 0);
        REQUIRE(tree.nodes.empty());
        REQUIRE(tree.neigh.empty());
        REQUIRE_FALSE(isValid(tree));
    }

    SECTION("explicit root does not create nodes")
    {
        const TopologyTree tree(42);

        REQUIRE(tree.root == 42);
        REQUIRE(tree.size() == 0);
        REQUIRE(tree.nodes.empty());
        REQUIRE(tree.neigh.empty());
        REQUIRE_FALSE(isValid(tree));
    }
}

TEST_CASE("TopologyTree edge insertion", "[tree][construction]")
{
    TopologyTree tree(10);

    SECTION("an edge creates both endpoints with symmetric neighbors")
    {
        tree.addEdge(10, 20);

        REQUIRE(tree.size() == 2);
        REQUIRE(tree.neigh.at(10).from_int() == std::vector<int>{20});
        REQUIRE(tree.neigh.at(20).from_int() == std::vector<int>{10});
        REQUIRE(tree.neigh.at(10).pos(20) == 0);
        REQUIRE(tree.neigh.at(20).pos(10) == 0);
        REQUIRE(tree.root == 10);
        REQUIRE(tree.nodes.empty());
    }

    SECTION("branching preserves neighbor insertion order")
    {
        tree.addEdge(10, 30);
        tree.addEdge(10, 20);
        tree.addEdge(10, 40);

        REQUIRE(tree.size() == 4);
        REQUIRE(tree.neigh.at(10).from_int() == std::vector<int>{30, 20, 40});
        REQUIRE(tree.neigh.at(10).pos(30) == 0);
        REQUIRE(tree.neigh.at(10).pos(20) == 1);
        REQUIRE(tree.neigh.at(10).pos(40) == 2);
        for (int leaf : {20, 30, 40}) {
            REQUIRE(tree.neigh.at(leaf).from_int() == std::vector<int>{10});
        }
    }

    SECTION("duplicate edges do not duplicate neighbors")
    {
        tree.addEdge(10, 20);
        tree.addEdge(10, 20);
        tree.addEdge(20, 10);

        REQUIRE(tree.size() == 2);
        REQUIRE(tree.neigh.at(10).from_int() == std::vector<int>{20});
        REQUIRE(tree.neigh.at(20).from_int() == std::vector<int>{10});
    }

    SECTION("self edges are rejected without changing the tree")
    {
        REQUIRE_THROWS_AS(tree.addEdge(10, 10), std::invalid_argument);
        REQUIRE(tree.neigh.empty());

        tree.addEdge(10, 20);
        REQUIRE_THROWS_AS(tree.addEdge(20, 20), std::invalid_argument);
        REQUIRE(tree.size() == 2);
        REQUIRE(tree.neigh.at(10).from_int() == std::vector<int>{20});
        REQUIRE(tree.neigh.at(20).from_int() == std::vector<int>{10});
    }

    REQUIRE(isValid(tree));
}

TEST_CASE("TopologyTree physical nodes are registered separately", "[tree][construction]")
{
    TopologyTree tree(30);
    tree.addEdge(10, 30);
    tree.addEdge(20, 30);
    tree.addEdge(40, 30);
    tree.nodes = {10, 20, 40};

    REQUIRE(tree.size() == 4);
    REQUIRE(tree.root == 30);
    REQUIRE(tree.nodes == std::set<int>{10, 20, 40});
    REQUIRE(tree.nodes.count(30) == 0);
    for (int physical_node : tree.nodes) {
        REQUIRE(tree.neigh.count(physical_node) == 1);
        REQUIRE(tree.neigh.at(physical_node).from_int() == std::vector<int>{30});
    }
    REQUIRE(isValid(tree));
}

TEST_CASE("TopologyTree validation", "[tree][validation]")
{
    TopologyTree tree;
    tree.addEdge(0, 3);
    tree.addEdge(1, 3);
    tree.addEdge(2, 3);
    tree.nodes = {0, 1, 2};

    REQUIRE(areNeighborsDefined(tree));
    REQUIRE(areEdgesSymmetric(tree));
    REQUIRE(isConnected(tree));
    REQUIRE(isTree(tree));
    REQUIRE(areNodesInNeigh(tree));
    REQUIRE(isRootInNeigh(tree));
    REQUIRE(isValid(tree));

    SECTION("undefined neighbors are rejected before traversal")
    {
        tree.neigh.erase(3);

        REQUIRE_FALSE(areNeighborsDefined(tree));
        REQUIRE_FALSE(isValid(tree));
    }

    SECTION("asymmetric edges are rejected")
    {
        tree.neigh.at(3).remove(0);

        REQUIRE_FALSE(areEdgesSymmetric(tree));
        REQUIRE_FALSE(isValid(tree));
    }

    SECTION("disconnected components are rejected")
    {
        tree.addEdge(10, 11);

        REQUIRE_FALSE(isConnected(tree));
        REQUIRE_FALSE(isValid(tree));
    }

    SECTION("cycles are rejected")
    {
        tree.addEdge(0, 1);

        REQUIRE(isConnected(tree));
        REQUIRE_FALSE(isTree(tree));
        REQUIRE_FALSE(isValid(tree));
    }

    SECTION("physical nodes missing from adjacency are rejected")
    {
        tree.nodes.insert(99);

        REQUIRE_FALSE(areNodesInNeigh(tree));
        REQUIRE_FALSE(isValid(tree));
    }

    SECTION("a root missing from adjacency is rejected")
    {
        tree.root = 99;

        REQUIRE_FALSE(isRootInNeigh(tree));
        REQUIRE_FALSE(isValid(tree));
    }
}

TEST_CASE("TopologyTree single-node validation", "[tree][validation]")
{
    TopologyTree tree(42);
    tree.neigh[42];
    tree.nodes.insert(42);

    REQUIRE(isConnected(tree));
    REQUIRE(isTree(tree));
    REQUIRE(isValid(tree));
}

TEST_CASE("Tucker tree construction", "[tree][construction][tucker]")
{
    for (const auto& dimensions : std::vector<std::pair<int, int>>{
             {1, 1}, {1, 3}, {2, 1}, {2, 3}, {3, 1}, {4, 2}, {6, 3}}) {
        const auto [dim, nBit] = dimensions;
        CAPTURE(dim, nBit);
        const auto tree = xfac_quad::makeTuckerTree(dim, nBit);
        const auto expected_size = static_cast<std::size_t>(
            dim == 1 ? nBit : dim * (nBit + 1) - 2);

        REQUIRE(tree.root == 0);
        REQUIRE(tree.size() == expected_size);
        REQUIRE(tree.nodes.size() == static_cast<std::size_t>(dim * nBit));
        REQUIRE(isValid(tree));
        for (int node = 0; node < dim * nBit; ++node) {
            REQUIRE(tree.nodes.count(node) == 1);
        }
        for (std::size_t node = tree.nodes.size(); node < tree.size(); ++node) {
            REQUIRE(tree.nodes.count(static_cast<int>(node)) == 0);
            REQUIRE(tree.neigh.at(static_cast<int>(node)).size() == 3);
        }
    }
}

TEST_CASE("Tree printing uses compact downward branches and physical-leg stubs", "[tree][print]")
{
    const auto tree = xfac_quad::makeTuckerTree(4, 2);
    std::ostringstream out;
    tree.print(out);
    REQUIRE(out.str() ==
        "----8---9----\n"
        "|   |   |   |\n"
        "1-  3-  5-  7-\n"
        "|   |   |   |\n"
        "0-  2-  4-  6-\n");
}

TEST_CASE("Physical-leg labels follow node IDs in either grid bit order", "[tree][print]")
{
    const bool reversed_bits = GENERATE(false, true);
    const auto tree = xfac_quad::makeTuckerTree(2, 3);
    const std::vector<std::string> labels = reversed_bits
        ? std::vector<std::string>{"x2", "x1", "x0", "y2", "y1", "y0"}
        : std::vector<std::string>{"x0", "x1", "x2", "y0", "y1", "y2"};
    std::ostringstream out;
    tree.print(labels, out);
    const std::string expected = reversed_bits
        ? "-------\n|     |\n2-x0  5-y0\n|     |\n1-x1  4-y1\n|     |\n0-x2  3-y2\n"
        : "-------\n|     |\n2-x2  5-y2\n|     |\n1-x1  4-y1\n|     |\n0-x0  3-y0\n";
    REQUIRE(out.str() == expected);
    std::ostringstream stream_first;
    tree.print(stream_first, labels);
    REQUIRE(stream_first.str() == expected);
}

TEST_CASE("Physical-leg labels use node IDs rather than physical-node positions", "[tree][print]")
{
    TopologyTree tree(42);
    tree.neigh[42];
    tree.nodes.insert(42);
    std::vector<std::string> labels(43);
    labels[0] = "wrong";
    labels[42] = "time";
    std::ostringstream out;
    tree.print(labels, out);
    REQUIRE(out.str() == "42-time\n");
}

TEST_CASE("Junctions ignore physical-leg labels", "[tree][print]")
{
    const auto tree = xfac_quad::makeTuckerTree(3, 1);
    const std::vector<std::string> labels{"x0", "y0", "z0", "ignored_junction_label"};
    std::ostringstream out;
    tree.print(labels, out);
    REQUIRE(out.str() == "------3------\n|     |     |\n0-x0  1-y0  2-z0\n");
}

TEST_CASE("Long physical-leg labels remain aligned for twenty variables", "[tree][print]")
{
    const int dim = 20, bits = 12;
    const auto tree = xfac_quad::makeTuckerTree(dim, bits);
    std::vector<std::string> labels(dim * bits);
    for (int variable = 0; variable < dim; ++variable)
        for (int bit = 0; bit < bits; ++bit)
            labels[variable * bits + bit] = "variable_" + std::to_string(variable) + "_bit_" + std::to_string(bit);
    std::size_t pitch = 0;
    for (const auto& [node, neighbors] : tree.neigh) {
        const auto id = std::to_string(node);
        pitch = std::max(pitch, id.size() + 3);
        if (tree.nodes.contains(node))
            pitch = std::max(pitch, id.size() + 1 + labels.at(node).size() + 2);
    }
    std::ostringstream out;
    tree.print(labels, out);
    std::istringstream input(out.str());
    std::vector<std::string> lines;
    for (std::string line; std::getline(input, line);) lines.push_back(line);
    REQUIRE(lines.size() == static_cast<std::size_t>(2 * bits + 1));
    for (int variable = 0; variable < dim; ++variable)
        for (int level = 0; level < bits; ++level) {
            const int node = (variable + 1) * bits - 1 - level;
            const auto text = std::to_string(node) + "-" + labels.at(node);
            REQUIRE(lines.at(2 * level + 1).at(variable * pitch) == '|');
            REQUIRE(lines.at(2 * level + 2).substr(variable * pitch, text.size()) == text);
        }
}

TEST_CASE("Invalid physical-leg labels are rejected before printing", "[tree][print]")
{
    const auto tree = xfac_quad::makeTuckerTree(2, 3);
    std::vector<std::string> labels(6, "x0");
    SECTION("list does not cover every physical node ID") { labels.resize(5); }
    SECTION("newline") { labels[0] = "x\n0"; }
    SECTION("carriage return") { labels[0] = "x\r0"; }
    SECTION("tab") { labels[0] = "x\t0"; }
    std::ostringstream out;
    REQUIRE_THROWS_AS(tree.print(labels, out), std::invalid_argument);
    REQUIRE(out.str().empty());
}

TEST_CASE("Tree printing handles empty, single-site, and linear trees", "[tree][print]")
{
    std::ostringstream out;
    SECTION("empty") {
        TopologyTree{}.print(out);
        REQUIRE(out.str() == "(empty tree)\n");
    }
    SECTION("single site") {
        xfac_quad::makeTuckerTree(1, 1).print(out);
        REQUIRE(out.str() == "0-\n");
    }
    SECTION("one variable") {
        xfac_quad::makeTuckerTree(1, 3).print(out);
        REQUIRE(out.str() == "2-\n|\n1-\n|\n0-\n");
    }
    SECTION("two variables connected at their endpoints") {
        xfac_quad::makeTuckerTree(2, 3).print(out);
        REQUIRE(out.str() ==
            "-----\n|   |\n2-  5-\n|   |\n1-  4-\n|   |\n0-  3-\n");
    }
}

TEST_CASE("Tree printing aligns up to twenty variables and multi-digit IDs", "[tree][print]")
{
    const int dim = GENERATE(3, 4, 20);
    const int bits = GENERATE(1, 3, 30);
    CAPTURE(dim, bits);
    const auto tree = xfac_quad::makeTuckerTree(dim, bits);
    std::ostringstream out;
    tree.print(out);
    const auto text = out.str();
    REQUIRE(text.find_first_not_of("0123456789 -|\n") == std::string::npos);

    std::istringstream rows(text);
    std::vector<std::string> lines;
    for (std::string line; std::getline(rows, line);) {
        REQUIRE_FALSE(line.empty());
        REQUIRE(line.back() != ' ');
        lines.push_back(line);
    }
    REQUIRE(lines.size() == static_cast<std::size_t>(2 * bits + 1));
    const auto pitch = std::to_string(tree.neigh.rbegin()->first).size() + 3;
    for (int variable = 0; variable < dim; ++variable)
        for (int level = 0; level < bits; ++level) {
            const auto column = variable * pitch;
            const auto label = std::to_string((variable + 1) * bits - 1 - level) + "-";
            REQUIRE(lines.at(2 * level + 1).at(column) == '|');
            REQUIRE(lines.at(2 * level + 2).substr(column, label.size()) == label);
        }

    // Every actual node appears once, and routing introduces no extra node labels.
    auto labels = text;
    for (char& c : labels)
        if (c == '-' || c == '|') c = ' ';
    std::istringstream input(labels);
    std::map<int, int> occurrences;
    for (int node; input >> node;) ++occurrences[node];
    REQUIRE(input.eof());
    REQUIRE(occurrences.size() == tree.size());
    for (const auto& [node, neighbors] : tree.neigh)
        REQUIRE(occurrences.at(node) == 1);
}

TEST_CASE("Tree printing supports unequal branch lengths", "[tree][print]")
{
    auto tree = xfac_quad::makeTuckerTree(3, 2);
    tree.addEdge(7, 0);
    tree.nodes.insert(7);
    auto& path = tree.branches->at(0).nodes;
    path.insert(path.begin(), 7);
    std::ostringstream out;
    tree.print(out);
    REQUIRE(out.str() ==
        "----6----\n|   |   |\n1-  3-  5-\n|   |   |\n0-  2-  4-\n|\n7-\n");
}

TEST_CASE("Tree printing falls back to the rooted topology and ignores dummy legs", "[tree][print]")
{
    const bool incompatible_metadata = GENERATE(false, true);
    TopologyTree tree(10);
    tree.addEdge(10, 2);
    tree.addEdge(10, 30);
    tree.addEdge(10, 100);
    tree.nodes = {2, 30, 100};
    tree.neigh.at(2).push_back(-1);
    if (incompatible_metadata)
        tree.branches = std::vector<xfac_quad::Branch>{{{2, 2}, 10}};
    const auto original = tree;
    std::ostringstream out;
    tree.print(out);
    REQUIRE(out.str() == "      10\n      |\n-------------\n2-    30-   100-\n");
    require_same_topology(tree, original);
}

TEST_CASE("Tree printing rejects invalid graphs without producing partial output", "[tree][print]")
{
    TopologyTree tree;
    SECTION("cycle") {
        tree.addEdge(0, 1);
        tree.addEdge(1, 2);
        tree.addEdge(2, 0);
    }
    SECTION("disconnected") {
        tree.neigh[0];
        tree.neigh[1];
    }
    SECTION("undefined neighbor") {
        tree.neigh[0].push_back(1);
    }
    SECTION("missing root") {
        tree.neigh[1];
    }
    std::ostringstream out;
    REQUIRE_THROWS_AS(tree.print(out), std::invalid_argument);
    REQUIRE(out.str().empty());
}

TEST_CASE("Branch and TopologyTree metadata are optional by default", "[tree][branch]")
{
    const xfac_quad::Branch branch;
    REQUIRE(branch.nodes.empty());
    REQUIRE(branch.attachment == -1);
    REQUIRE_FALSE(TopologyTree{}.branches.has_value());
    REQUIRE_FALSE(TopologyTree{42}.branches.has_value());
}

TEST_CASE("Tucker branches follow each variable's contiguous grid-bit block", "[tree][branch][tucker]")
{
    for (const auto& [dim, nBit] : std::vector<std::pair<int, int>>{
             {1, 1}, {1, 4}, {2, 1}, {2, 3}, {2, 4}, {3, 1}, {3, 4}, {4, 2}, {6, 3}}) {
        CAPTURE(dim, nBit);
        const auto tree = xfac_quad::makeTuckerTree(dim, nBit);
        REQUIRE(tree.branches.has_value());
        REQUIRE(tree.branches->size() == static_cast<std::size_t>(dim));
        std::set<int> covered;
        for (int variable = 0; variable < dim; ++variable) {
            CAPTURE(variable);
            const auto& branch = tree.branches->at(variable);
            REQUIRE(branch.nodes.size() == static_cast<std::size_t>(nBit));
            for (int bit = 0; bit < nBit; ++bit) {
                const int node = branch.nodes.at(bit);
                REQUIRE(node == variable * nBit + bit);
                REQUIRE(tree.nodes.count(node) == 1);
                REQUIRE(covered.insert(node).second);
                if (bit > 0)
                    REQUIRE(tree.neigh.at(branch.nodes.at(bit - 1)).to_int().count(node) == 1);
            }
            const int expected_attachment = dim == 1 ? -1
                : dim == 2 ? (2 - variable) * nBit - 1
                : variable == 0 ? dim * nBit
                : variable == dim - 1 ? dim * (nBit + 1) - 3
                : dim * nBit + variable - 1;
            REQUIRE(branch.attachment == expected_attachment);
            if (branch.attachment != -1) {
                REQUIRE(tree.neigh.at(branch.nodes.back()).to_int().count(branch.attachment) == 1);
                for (int node : branch.nodes)
                    REQUIRE(node != branch.attachment);
            }
        }
        REQUIRE(covered == tree.nodes);
    }
}

TEST_CASE("TopologyTree branch metadata roundtrips through filename and stream I/O", "[tree][branch][io]")
{
    const int dim = GENERATE(1, 2, 3, 6);
    const int nBit = GENERATE(2, 3);
    const int metadata = GENERATE(0, 1, 2); // absent, present but empty, populated
    const bool use_filename = GENERATE(false, true);
    CAPTURE(dim, nBit, metadata, use_filename);
    auto original = xfac_quad::makeTuckerTree(dim, nBit);
    if (metadata == 0) original.branches.reset();
    if (metadata == 1) original.branches->clear();
    original.root = dim * nBit - 1; // Preserve a non-default root too.
    TemporaryTopologyFile file;
    if (use_filename) {
        original.save(file.path.string());
    } else {
        std::ostringstream out;
        original.save(out);
        const bool versioned = out.str().find("XFAC_QUAD_TREE_V2\n") == 0;
        REQUIRE(versioned == original.branches.has_value());
        file.write(out.str());
    }
    {
        std::ofstream out(file.path, std::ios::app);
        REQUIRE(out.good());
        out << "FOLLOWING_PAYLOAD 123\n";
    }
    if (use_filename)
        require_same_topology(TopologyTree::load(file.path.string()), original);
    std::ifstream in(file.path);
    REQUIRE(in.good());
    require_same_topology(TopologyTree::load(in), original);
    std::string marker;
    int value = 0;
    REQUIRE(static_cast<bool>(in >> marker >> value));
    REQUIRE(marker == "FOLLOWING_PAYLOAD");
    REQUIRE(value == 123);
}

TEST_CASE("Branch serialization preserves nonconsecutive IDs and an absent attachment", "[tree][branch][io]")
{
    TopologyTree original(100);
    original.addEdge(42, 7);
    original.addEdge(7, 100);
    original.addEdge(100, 9);
    original.nodes = {42, 7, 100, 9};
    original.branches = std::vector<xfac_quad::Branch>{
        {{42, 7, 100}, 9}, {{9}, 100}, {{42, 7, 100, 9}, -1}};
    TemporaryTopologyFile file;
    original.save(file.path.string());
    require_same_topology(TopologyTree::load(file.path.string()), original);
}

TEST_CASE("TopologyTree loads independent legacy fixtures without consuming following data", "[tree][branch][io][legacy]")
{
    TemporaryTopologyFile file;
    file.write("10\n2\n10 20\n3\n10 1 30\n20 1 30\n30 2 10 20\nPAYLOAD\n");
    std::ifstream in(file.path);
    const auto tree = TopologyTree::load(in);
    REQUIRE(tree.root == 10);
    REQUIRE(tree.nodes == std::set<int>{10, 20});
    REQUIRE(tree.neigh.at(10).from_int() == std::vector<int>{30});
    REQUIRE(tree.neigh.at(20).from_int() == std::vector<int>{30});
    REQUIRE(tree.neigh.at(30).from_int() == std::vector<int>{10, 20});
    REQUIRE_FALSE(tree.branches.has_value());
    REQUIRE(isValid(tree));
    std::string payload;
    REQUIRE(static_cast<bool>(in >> payload));
    REQUIRE(payload == "PAYLOAD");
    in.close();

    // An independent legacy single-node file also preserves its empty adjacency.
    file.write("42\n1\n42\n1\n42 0\n");
    const auto single = TopologyTree::load(file.path.string());
    REQUIRE(single.neigh.count(42) == 1);
    REQUIRE(single.neigh.at(42).size() == 0);
    REQUIRE_FALSE(single.branches.has_value());
    REQUIRE(isValid(single));
}

TEST_CASE("TopologyTree rejects malformed branch metadata and unknown versions", "[tree][branch][io]")
{
    TemporaryTopologyFile file;
    SECTION("unknown version") {
        file.write("XFAC_QUAD_TREE_V999\n");
        REQUIRE_THROWS_AS(TopologyTree::load(file.path.string()), std::runtime_error);
    }
    SECTION("missing or invalid branch fields") {
        const std::string prefix = "XFAC_QUAD_TREE_V2\n0\n1\n0\n1\n0 0\n";
        for (const std::string& suffix : std::vector<std::string>{
                 "", "-1\n", "1\n", "1\n9 -1\n", "1\n9 2 4\n", "1\n9 1 invalid\n"}) {
            CAPTURE(suffix);
            file.write(prefix + suffix);
            REQUIRE_THROWS_AS(TopologyTree::load(file.path.string()), std::runtime_error);
        }
    }
}

TEST_CASE("Tucker tree rejects nonpositive dimensions", "[tree][construction][tucker]")
{
    REQUIRE_THROWS_AS(xfac_quad::makeTuckerTree(0, 2), std::invalid_argument);
    REQUIRE_THROWS_AS(xfac_quad::makeTuckerTree(-1, 2), std::invalid_argument);
    REQUIRE_THROWS_AS(xfac_quad::makeTuckerTree(2, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(xfac_quad::makeTuckerTree(2, -1), std::invalid_argument);
}
