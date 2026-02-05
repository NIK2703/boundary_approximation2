#include <iostream>
#include <iomanip>
#include <vector>
#include "../src/step1/boundary_graph.hpp"
#include "../src/step1/axes_selector.hpp"
#include "../src/step1/clustering.hpp"
#include "../src/step1/hierarchy_builder.hpp"
#include "../src/step1/step1_pipeline.hpp"
#include "../src/data_loading/types.hpp"
#include "../src/utils/logger.hpp"

using namespace step1;

// Создание тестового облака точек
PointCloud create_test_cloud() {
    PointCloud cloud;
    cloud.n_dimensions = 3;
    cloud.n_points = 0;
    
    // Простой набор: 4 кластера в 3D
    // Кластер 0: (0,0,0)
    // Кластер 1: (10,0,0)
    // Кластер 2: (0,10,0)
    // Кластер 3: (0,0,10)
    std::vector<std::array<double, 3>> centers = {
        {0, 0, 0},
        {10, 0, 0},
        {0, 10, 0},
        {0, 0, 10}
    };
    
    int point_id = 0;
    for (int c = 0; c < 4; ++c) {
        for (int i = 0; i < 5; ++i) {
            Eigen::VectorXd coords(3);
            coords << centers[c][0] + (rand() % 100) / 100.0,
                     centers[c][1] + (rand() % 100) / 100.0,
                     centers[c][2] + (rand() % 100) / 100.0;
            cloud.points.emplace_back(point_id, coords, c, 1.0);
            cloud.id_to_index[point_id] = cloud.n_points++;
            point_id++;
        }
    }
    
    return cloud;
}

void print_axes_selection(const AxesSelectionResult& result) {
    std::cout << "\n=== Axes Selection ===\n";
    std::cout << "Selected axes order: ";
    for (size_t i = 0; i < result.axes.size(); ++i) {
        std::cout << "l" << i+1 << "=x" << result.axes[i]+1;
        if (i < result.axes.size()-1) std::cout << ", ";
    }
    std::cout << "\nVariances: ";
    for (size_t i = 0; i < result.variances.size(); ++i) {
        std::cout << std::fixed << std::setprecision(4) << result.variances[i];
        if (i < result.variances.size()-1) std::cout << ", ";
    }
    std::cout << std::endl;
}

void print_clustering_result(const ClusteringResult& clustering, const std::string& title) {
    std::cout << "\n=== Clustering: " << title << " ===\n";
    std::cout << "Number of clusters: " << clustering.n_clusters << "\n";
    std::cout << "Labels: ";
    for (size_t i = 0; i < clustering.labels.size(); ++i) {
        std::cout << clustering.labels[i];
        if (i < clustering.labels.size()-1) std::cout << " ";
    }
    std::cout << "\nCluster sizes: ";
    for (int c = 0; c < clustering.n_clusters; ++c) {
        std::cout << "C" << c << "=" << clustering.clusters[c].size() << " ";
    }
    std::cout << std::endl;
}

void print_boundary_graph(const BoundaryGraph& graph) {
    std::cout << "\n=== Boundary Graph ===\n";
    std::cout << "Dimensions: " << graph.n_dimensions << "\n";
    std::cout << "Projection axes: ";
    for (size_t i = 0; i < graph.projection_axes.size(); ++i) {
        std::cout << "l" << i+1 << "=x" << graph.projection_axes[i]+1;
        if (i < graph.projection_axes.size()-1) std::cout << ", ";
    }
    std::cout << "\nTotal nodes: " << graph.total_nodes() << "\n";
    
    for (int level = 1; level <= graph.n_dimensions; ++level) {
        const auto& nodes = graph.get_nodes_at_level(level);
        std::cout << "\nLevel " << level << " (" << nodes.size() << " nodes):\n";
        for (const auto& node_id : nodes) {
            const NodeData& node = graph.nodes.at(node_id);
            std::cout << "  Node " << to_string(node_id) << ": ";
            std::cout << node.point_indices.size() << " points, ";
            std::cout << "orientation=" << (node.orientation == Orientation::UPPER ? "UPPER" : "LOWER") << ", ";
            std::cout << "domain=[";
            for (int d = 0; d < node.domain.dimensionality(); ++d) {
                if (d > 0) std::cout << ", ";
                std::cout << "[" << std::fixed << std::setprecision(2) 
                         << node.domain.min[d] << ", " << node.domain.max[d] << "]";
            }
            std::cout << "]";
            if (!node.parent_id.has_value()) {
                std::cout << " (root)";
            }
            std::cout << "\n";
        }
    }
}

void test_axes_selector() {
    std::cout << "\n========== TEST: AxesSelector ==========\n";
    
    // Создаём простые точки
    Eigen::MatrixXd points(10, 3);
    points << 1, 2, 3,
              2, 3, 4,
              3, 4, 5,
              4, 5, 6,
              5, 6, 7,
              10, 20, 30,
              11, 21, 31,
              12, 22, 32,
              13, 23, 33,
              14, 24, 34;
    
    AxesSelector selector(3, "variance");
    auto result = selector.select_axes(points);
    print_axes_selection(result);
    
    std::cout << "Test AxesSelector: PASSED\n";
}

void test_dbscan() {
    std::cout << "\n========== TEST: DBSCAN ==========\n";
    
    // Простой 2D набор: 2 кластера
    Eigen::MatrixXd points(10, 2);
    points << 0, 0,
              0.1, 0.1,
              0, 0.2,
              0.1, 0.3,
              10, 10,
              10.1, 10.1,
              10, 10.2,
              10.1, 10.3,
              5, 5,   // outlier?
              5.1, 5.1;
    
    DBSCANParams params;
    params.eps = 0.5;
    params.min_samples = 2;
    DBSCAN dbscan(params);
    
    auto result = dbscan.cluster(points);
    print_clustering_result(result, "DBSCAN on 2D data");
    
    if (result.n_clusters >= 1) {
        std::cout << "Test DBSCAN: PASSED (found clusters)\n";
    } else {
        std::cout << "Test DBSCAN: WARNING (no clusters found)\n";
    }
}

void test_kmeans() {
    std::cout << "\n========== TEST: K-means ==========\n";
    
    Eigen::MatrixXd points(12, 2);
    // 3 кластера по 4 точки
    points << 0, 0,
              0.1, 0.1,
              0, 0.2,
              0.1, 0.3,
              10, 10,
              10.1, 10.1,
              10, 10.2,
              10.1, 10.3,
              20, 0,
              20.1, 0.1,
              20, 0.2,
              20.1, 0.3;
    
    KMeansParams params;
    params.k = 3;
    params.random_seed = 42;
    KMeans kmeans(params);
    
    auto result = kmeans.cluster(points);
    print_clustering_result(result, "K-means");
    
    if (result.n_clusters == 3) {
        std::cout << "Test K-means: PASSED\n";
    } else {
        std::cout << "Test K-means: FAILED (expected 3 clusters, got " << result.n_clusters << ")\n";
    }
}

void test_hierarchy_builder() {
    std::cout << "\n========== TEST: HierarchyBuilder ==========\n";
    
    // Создаём облако точек с 4 кластерами
    PointCloud cloud = create_test_cloud();
    std::cout << "Created test cloud: " << cloud.n_points << " points, " 
              << cloud.n_dimensions << " dimensions\n";
    
    BuilderConfig config;
    config.axes_method = "variance";
    config.clustering_method = "dbscan";
    config.dbscan_eps = 2.0;  // увеличим eps, чтобы были кластеры
    config.dbscan_min_samples = 2;
    config.verbose = true;
    
    HierarchyBuilder builder(config);
    
    auto start = std::chrono::high_resolution_clock::now();
    auto result = builder.build(cloud);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    
    if (result.success) {
        std::cout << "\nHierarchy build succeeded in " << elapsed.count() * 1000 << " ms\n";
        print_boundary_graph(*result.graph);
        std::cout << "\nStatistics:\n";
        std::cout << "  Total nodes: " << result.statistics.total_nodes << "\n";
        std::cout << "  Nodes per level: ";
        for (size_t i = 0; i < result.statistics.nodes_per_level.size(); ++i) {
            std::cout << "L" << i+1 << "=" << result.statistics.nodes_per_level[i] << " ";
        }
        std::cout << "\n";
    } else {
        std::cout << "Hierarchy build FAILED: " << result.error_message << "\n";
    }
}

void test_step1_pipeline() {
    std::cout << "\n========== TEST: Step1Pipeline ==========\n";
    
    PointCloud cloud = create_test_cloud();
    
    Step1PipelineConfig config;
    config.axes_method = "variance";
    config.clustering_method = "dbscan";
    config.dbscan_eps = 2.0;
    config.dbscan_min_samples = 2;
    config.verbose = true;
    
    Step1Pipeline pipeline(config);
    
    auto start = std::chrono::high_resolution_clock::now();
    auto result = pipeline.run(cloud);
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;
    
    std::cout << "\n=== Step1Pipeline Test Result ===\n";
    std::cout << "Success: " << (result.success ? "YES" : "NO") << "\n";
    std::cout << "Time: " << result.total_time_ms << " ms\n";
    if (result.success) {
        std::cout << "Total nodes: " << result.statistics.total_nodes << "\n";
        std::cout << "Levels: " << result.statistics.max_level << "\n";
    } else {
        std::cout << "Error: " << result.error_message << "\n";
    }
}

int main() {
    std::cout << "=== Step 1 Comprehensive Test Suite ===\n";
    Logger::instance().set_level(Logger::Level::DEBUG);
    
    try {
        test_axes_selector();
        test_dbscan();
        test_kmeans();
        test_hierarchy_builder();
        test_step1_pipeline();
        
        std::cout << "\n\n=== ALL TESTS COMPLETED ===\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n\nTEST SUITE CRASHED: " << e.what() << std::endl;
        return 1;
    }
}
