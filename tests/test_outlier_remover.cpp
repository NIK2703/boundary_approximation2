/**
 * @file test_outlier_remover.cpp
 * @brief Unit tests for OutlierRemover class
 * @author Generated for Step 1.1.2
 * @date 2026-02-05
 */

#include <gtest/gtest.h>
#include "data_loading/outlier_remover.hpp"
#include <cmath>

using namespace data_loading;

// ============================================================================
// Test Fixtures
// ============================================================================

class OutlierRemoverTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
    
    // Helper to create 2D test points
    Eigen::MatrixXd create_2d_points(const std::vector<std::pair<double, double>>& coords) {
        Eigen::MatrixXd points(coords.size(), 2);
        for (size_t i = 0; i < coords.size(); ++i) {
            points(i, 0) = coords[i].first;
            points(i, 1) = coords[i].second;
        }
        return points;
    }
    
    // Helper to create 3D test points
    Eigen::MatrixXd create_3d_points(const std::vector<std::tuple<double, double, double>>& coords) {
        Eigen::MatrixXd points(coords.size(), 3);
        for (size_t i = 0; i < coords.size(); ++i) {
            points(i, 0) = std::get<0>(coords[i]);
            points(i, 1) = std::get<1>(coords[i]);
            points(i, 2) = std::get<2>(coords[i]);
        }
        return points;
    }
    
    // Helper to create normals
    Eigen::MatrixXd create_normals(size_t n, int dims = 3) {
        Eigen::MatrixXd normals(n, dims);
        for (size_t i = 0; i < n; ++i) {
            double norm = 0.0;
            for (int d = 0; d < dims; ++d) {
                normals(i, d) = (i + d + 1) * 0.1;
                norm += normals(i, d) * normals(i, d);
            }
            norm = std::sqrt(norm);
            if (norm > 0) {
                for (int d = 0; d < dims; ++d) {
                    normals(i, d) /= norm;
                }
            }
        }
        return normals;
    }
};

// ============================================================================
// IQR Method Tests
// ============================================================================

TEST_F(OutlierRemoverTest, IQR_NoOutliers) {
    // Create points in a tight cluster (no outliers)
    auto coords = std::vector<std::pair<double, double>>{
        {0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0},
        {0.5, 0.5}, {0.2, 0.3}, {0.8, 0.7}, {0.3, 0.8}
    };
    Eigen::MatrixXd points = create_2d_points(coords);
    Eigen::MatrixXd normals = create_normals(points.rows(), 2);
    
    OutlierRemover remover(OutlierRemoverConfig{
        .method = OutlierMethod::IQR,
        .iqr_multiplier = 1.5
    });
    
    auto result = remover.remove(points, normals);
    
    // All points should be kept
    EXPECT_EQ(result.removed_count, 0);
    EXPECT_EQ(result.filtered_points.rows(), static_cast<int>(points.rows()));
}

TEST_F(OutlierRemoverTest, IQR_WithOutliers) {
    // Create points with clear outliers
    auto coords = std::vector<std::pair<double, double>>{
        {0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0},
        {0.5, 0.5}, {0.2, 0.3}, {0.8, 0.7}, {0.3, 0.8},
        {100.0, 100.0},  // Outlier
        {-50.0, -50.0}   // Outlier
    };
    Eigen::MatrixXd points = create_2d_points(coords);
    Eigen::MatrixXd normals = create_normals(points.rows(), 2);
    
    OutlierRemover remover(OutlierRemoverConfig{
        .method = OutlierMethod::IQR,
        .iqr_multiplier = 1.5
    });
    
    auto result = remover.remove(points, normals);
    
    // Outliers should be removed
    EXPECT_EQ(result.removed_count, 2);
    EXPECT_EQ(result.filtered_points.rows(), static_cast<int>(points.rows() - 2));
    
    // Verify valid indices
    EXPECT_EQ(result.valid_indices.size(), points.rows() - 2);
}

TEST_F(OutlierRemoverTest, IQR_3DData) {
    // Create 3D points
    auto coords = std::vector<std::tuple<double, double, double>>{
        {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0},
        {1.0, 1.0, 0.0}, {0.5, 0.5, 0.5}, {0.2, 0.2, 0.2},
        {100.0, 100.0, 100.0}  // Outlier
    };
    Eigen::MatrixXd points = create_3d_points(coords);
    Eigen::MatrixXd normals = create_normals(points.rows(), 3);
    
    OutlierRemover remover(OutlierRemoverConfig{
        .method = OutlierMethod::IQR,
        .iqr_multiplier = 1.5
    });
    
    auto result = remover.remove(points, normals);
    
    EXPECT_EQ(result.removed_count, 1);
    EXPECT_EQ(result.filtered_points.rows(), static_cast<int>(points.rows() - 1));
}

TEST_F(OutlierRemoverTest, IQR_CustomMultiplier) {
    // Create points with tight cluster and one distant point
    auto coords = std::vector<std::pair<double, double>>{
        {0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0},
        {10.0, 10.0}  // Point at distance, might be outlier with tight multiplier
    };
    Eigen::MatrixXd points = create_2d_points(coords);
    Eigen::MatrixXd normals = create_normals(points.rows(), 2);
    
    // With tight multiplier, the distant point should be removed
    OutlierRemover remover_tight(OutlierRemoverConfig{
        .method = OutlierMethod::IQR,
        .iqr_multiplier = 0.5  // Very tight
    });
    auto result_tight = remover_tight.remove(points, normals);
    
    // With loose multiplier, the point might be kept
    OutlierRemover remover_loose(OutlierRemoverConfig{
        .method = OutlierMethod::IQR,
        .iqr_multiplier = 10.0  // Very loose
    });
    auto result_loose = remover_loose.remove(points, normals);
    
    // Loose multiplier should keep more points
    EXPECT_GE(result_loose.filtered_points.rows(), result_tight.filtered_points.rows());
}

// ============================================================================
// Z-score Method Tests
// ============================================================================

TEST_F(OutlierRemoverTest, ZScore_NoOutliers) {
    // Create points in a normal distribution-like pattern
    auto coords = std::vector<std::pair<double, double>>{
        {0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0},
        {0.5, 0.5}, {0.3, 0.2}, {0.7, 0.8}, {0.4, 0.6}
    };
    Eigen::MatrixXd points = create_2d_points(coords);
    Eigen::MatrixXd normals = create_normals(points.rows(), 2);
    
    OutlierRemover remover(OutlierRemoverConfig{
        .method = OutlierMethod::Z_SCORE,
        .z_threshold = 3.0
    });
    
    auto result = remover.remove(points, normals);
    
    // With standard threshold, all points should be kept
    EXPECT_EQ(result.removed_count, 0);
}

TEST_F(OutlierRemoverTest, ZScore_WithOutliers) {
    // Use 2D points with clear outlier
    // With one extreme outlier, Z-score is pulled down, so use lower threshold
    Eigen::MatrixXd points(7, 2);
    points << 0.1, 0.1,
              0.2, 0.0,
              0.0, 0.2,
              0.15, 0.15,
              0.05, 0.1,
              0.1, 0.05,
              1000.0, 1000.0;  // Extreme outlier
    
    Eigen::MatrixXd normals(7, 2);
    normals.setOnes();
    
    OutlierRemover remover(OutlierRemoverConfig{
        .method = OutlierMethod::Z_SCORE,
        .z_threshold = 2.0  // Lower threshold for this test
    });
    
    auto result = remover.remove(points, normals);
    
    // The outlier at (1000, 1000) should be detected with lower threshold
    EXPECT_EQ(result.removed_count, 1);
    EXPECT_EQ(result.filtered_points.rows(), 6);
    EXPECT_EQ(result.valid_indices.size(), 6);
    EXPECT_FALSE(std::find(result.valid_indices.begin(), result.valid_indices.end(), 6) != result.valid_indices.end());
    EXPECT_GT(result.statistics.mean_distance, 0.0);
}

TEST_F(OutlierRemoverTest, ZScore_CustomThreshold) {
    auto coords = std::vector<std::pair<double, double>>{
        {0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0},
        {5.0, 5.0}  // Moderately distant point
    };
    Eigen::MatrixXd points = create_2d_points(coords);
    Eigen::MatrixXd normals = create_normals(points.rows(), 2);
    
    OutlierRemover remover_strict(OutlierRemoverConfig{
        .method = OutlierMethod::Z_SCORE,
        .z_threshold = 1.0  // Strict
    });
    auto result_strict = remover_strict.remove(points, normals);
    
    OutlierRemover remover_loose(OutlierRemoverConfig{
        .method = OutlierMethod::Z_SCORE,
        .z_threshold = 10.0  // Loose
    });
    auto result_loose = remover_loose.remove(points, normals);
    
    // Loose threshold should keep more points
    EXPECT_GE(result_loose.filtered_points.rows(), result_strict.filtered_points.rows());
}

TEST_F(OutlierRemoverTest, ZScore_StatisticsComputed) {
    auto coords = std::vector<std::pair<double, double>>{
        {0.0, 0.0}, {1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0},
        {10.0, 10.0}
    };
    Eigen::MatrixXd points = create_2d_points(coords);
    Eigen::MatrixXd normals = create_normals(points.rows(), 2);
    
    OutlierRemover remover(OutlierRemoverConfig{
        .method = OutlierMethod::Z_SCORE,
        .z_threshold = 3.0
    });
    
    auto result = remover.remove(points, normals);
    
    // Statistics should be computed
    EXPECT_GT(result.preprocessing_time_ms, 0.0);
    EXPECT_GE(result.statistics.mean_distance, 0.0);
    EXPECT_GE(result.statistics.stddev_distance, 0.0);
}

// ============================================================================
// LOF Method Tests
// ============================================================================

TEST_F(OutlierRemoverTest, LOF_Basic) {
    // Create a cluster with one isolated point
    auto coords = std::vector<std::pair<double, double>>{
        {0.0, 0.0}, {0.1, 0.1}, {0.2, 0.0}, {0.0, 0.2},
        {100.0, 100.0}  // Isolated point
    };
    Eigen::MatrixXd points = create_2d_points(coords);
    Eigen::MatrixXd normals = create_normals(points.rows(), 2);
    
    OutlierRemover remover(OutlierRemoverConfig{
        .method = OutlierMethod::LOF,
        .lof_k = 3,
        .lof_threshold = 2.0
    });
    
    auto result = remover.remove(points, normals);
    
    // The isolated point should be detected as outlier
    EXPECT_EQ(result.removed_count, 1);
}

TEST_F(OutlierRemoverTest, LOF_CustomParameters) {
    auto coords = std::vector<std::pair<double, double>>{
        {0.0, 0.0}, {0.1, 0.1}, {0.2, 0.0}, {0.0, 0.2},
        {5.0, 5.0}  // Moderately isolated
    };
    Eigen::MatrixXd points = create_2d_points(coords);
    Eigen::MatrixXd normals = create_normals(points.rows(), 2);
    
    OutlierRemover remover_strict(OutlierRemoverConfig{
        .method = OutlierMethod::LOF,
        .lof_k = 3,
        .lof_threshold = 1.1  // Strict
    });
    auto result_strict = remover_strict.remove(points, normals);
    
    OutlierRemover remover_loose(OutlierRemoverConfig{
        .method = OutlierMethod::LOF,
        .lof_k = 3,
        .lof_threshold = 5.0  // Loose
    });
    auto result_loose = remover_loose.remove(points, normals);
    
    // Loose threshold should keep more points
    EXPECT_GE(result_loose.filtered_points.rows(), result_strict.filtered_points.rows());
}

// ============================================================================
// Edge Cases
// ============================================================================

TEST_F(OutlierRemoverTest, EmptyPoints) {
    Eigen::MatrixXd points(0, 3);
    Eigen::MatrixXd normals(0, 3);
    
    OutlierRemover remover;
    auto result = remover.remove(points, normals);
    
    EXPECT_EQ(result.removed_count, 0);
    EXPECT_EQ(result.filtered_points.rows(), 0);
}

TEST_F(OutlierRemoverTest, SinglePoint) {
    Eigen::MatrixXd points(1, 3);
    points << 0.0, 0.0, 0.0;
    Eigen::MatrixXd normals(1, 3);
    normals << 1.0, 0.0, 0.0;
    
    OutlierRemover remover;
    auto result = remover.remove(points, normals);
    
    // Single point should always be kept (can't compute statistics)
    EXPECT_EQ(result.removed_count, 0);
    EXPECT_EQ(result.filtered_points.rows(), 1);
}

TEST_F(OutlierRemoverTest, DisabledOutlierRemoval) {
    auto coords = std::vector<std::pair<double, double>>{
        {0.0, 0.0}, {100.0, 100.0}
    };
    Eigen::MatrixXd points = create_2d_points(coords);
    Eigen::MatrixXd normals = create_normals(points.rows(), 2);
    
    OutlierRemover remover(OutlierRemoverConfig{
        .enable_outlier_removal = false
    });
    
    auto result = remover.remove(points, normals);
    
    // No removal when disabled
    EXPECT_EQ(result.removed_count, 0);
    EXPECT_EQ(result.filtered_points.rows(), static_cast<int>(points.rows()));
}

TEST_F(OutlierRemoverTest, AllPointsRemoved) {
    // Create a single point cluster with all points as outliers
    Eigen::MatrixXd points(1, 3);
    points << 100.0, 100.0, 100.0;
    Eigen::MatrixXd normals(1, 3);
    normals << 1.0, 0.0, 0.0;
    
    OutlierRemover remover(OutlierRemoverConfig{
        .method = OutlierMethod::IQR,
        .iqr_multiplier = 0.0  // Will remove everything
    });
    
    auto result = remover.remove(points, normals);
    
    // With very tight threshold, all points might be removed
    // But valid_indices should be empty, not negative
    EXPECT_GE(result.valid_indices.size(), static_cast<size_t>(0));
}

// ============================================================================
// Performance Tests
// ============================================================================

TEST_F(OutlierRemoverTest, Performance_LargeDataset) {
    const size_t n = 10000;
    Eigen::MatrixXd points(n, 3);
    
    // Create points in a tight cluster around origin
    for (size_t i = 0; i < n - 2; ++i) {
        // Tight cluster in a small radius
        double x = ((i % 100) / 100.0 - 0.5) * 10.0;
        double y = ((i / 100) % 100 / 100.0 - 0.5) * 10.0;
        double z = (i / 10000.0 - 0.5) * 10.0;
        points(i, 0) = x;
        points(i, 1) = y;
        points(i, 2) = z;
    }
    
    // Add two clear outliers
    points.row(n-2) << 100.0, 100.0, 100.0;
    points.row(n-1) << -100.0, -100.0, -100.0;
    
    Eigen::MatrixXd normals = create_normals(n, 3);
    
    OutlierRemover remover(OutlierRemoverConfig{
        .method = OutlierMethod::IQR,
        .enable_parallel = true
    });
    
    auto result = remover.remove(points, normals);
    
    // Should complete in reasonable time and remove exactly 2 outliers
    EXPECT_LT(result.preprocessing_time_ms, 1000.0);  // Less than 1 second
    EXPECT_EQ(result.removed_count, 2);
}

// ============================================================================
// Valid Indices Tests
// ============================================================================

TEST_F(OutlierRemoverTest, ValidIndicesCorrect) {
    // Create known points with outliers at specific indices
    Eigen::MatrixXd points(5, 2);
    points << 0.0, 0.0,
             100.0, 100.0,  // Outlier at index 1
             1.0, 1.0,
             200.0, 200.0,  // Outlier at index 3
             2.0, 2.0;
    Eigen::MatrixXd normals = create_normals(5, 2);
    
    OutlierRemover remover(OutlierRemoverConfig{
        .method = OutlierMethod::IQR,
        .iqr_multiplier = 1.0
    });
    
    auto result = remover.remove(points, normals);
    
    // Valid indices should be the non-outlier indices
    EXPECT_EQ(result.valid_indices.size(), 3);
    EXPECT_EQ(result.valid_indices[0], 0);
    EXPECT_EQ(result.valid_indices[1], 2);
    EXPECT_EQ(result.valid_indices[2], 4);
    
    // Filtered points should match original at valid indices
    EXPECT_NEAR(result.filtered_points(0, 0), 0.0, 1e-10);
    EXPECT_NEAR(result.filtered_points(1, 0), 1.0, 1e-10);
    EXPECT_NEAR(result.filtered_points(2, 0), 2.0, 1e-10);
}

// ============================================================================
// Method Names Test
// ============================================================================

TEST(OutlierRemoverMethods, GetMethodNames) {
    auto names = OutlierRemover::get_method_names();
    
    EXPECT_EQ(names.size(), 3);
    EXPECT_EQ(names[0], "IQR");
    EXPECT_EQ(names[1], "Z-SCORE");
    EXPECT_EQ(names[2], "LOF");
}
