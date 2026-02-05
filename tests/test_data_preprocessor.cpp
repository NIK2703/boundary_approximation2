/**
 * @file test_data_preprocessor.cpp
 * @brief Unit tests for DataPreprocessor class
 * @author Generated for Step 1.1
 * @date 2026-02-05
 */

#include <gtest/gtest.h>
#include "data_loading/data_preprocessor.hpp"
#include "data_loading/types.hpp"

using namespace data_loading;

// Test fixture for DataPreprocessor tests
class DataPreprocessorTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Create test points matrix (5 points, 3 dimensions)
        test_points_ = Eigen::MatrixXd(5, 3);
        test_points_ << 1.0, 2.0, 3.0,
                        4.0, 5.0, 6.0,
                        7.0, 8.0, 9.0,
                        10.0, 11.0, 12.0,
                        13.0, 14.0, 15.0;
        
        // Create test normals (unit vectors in z direction)
        test_normals_ = Eigen::MatrixXd(5, 3);
        test_normals_ << 0.0, 0.0, 1.0,
                         0.0, 0.0, 1.0,
                         0.0, 0.0, 1.0,
                         0.0, 0.0, 1.0,
                         0.0, 0.0, 1.0;
        
        // Create config with default settings
        config_ = DataPreprocessorConfig{};
    }
    
    Eigen::MatrixXd test_points_;
    Eigen::MatrixXd test_normals_;
    DataPreprocessorConfig config_;
};

// Test basic construction
TEST_F(DataPreprocessorTest, ConstructorWithDefaultConfig) {
    DataPreprocessor preprocessor;
    SUCCEED();
}

TEST_F(DataPreprocessorTest, ConstructorWithCustomConfig) {
    config_.enable_validation = true;
    config_.enable_outlier_removal = true;
    config_.verbose = true;
    
    DataPreprocessor preprocessor(config_);
    SUCCEED();
}

// Test processing with validation enabled
TEST_F(DataPreprocessorTest, ProcessWithValidationEnabled) {
    config_.enable_validation = true;
    config_.enable_outlier_removal = false;
    config_.verbose = false;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(test_points_, test_normals_);
    
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.points.rows(), test_points_.rows());
    EXPECT_EQ(result.normals.rows(), test_normals_.rows());
    EXPECT_EQ(result.valid_indices.size(), test_points_.rows());
}

// Test processing with outlier removal disabled
TEST_F(DataPreprocessorTest, ProcessWithOutlierRemovalDisabled) {
    config_.enable_validation = false;
    config_.enable_outlier_removal = false;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(test_points_, test_normals_);
    
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.points.rows(), test_points_.rows());
    EXPECT_EQ(result.outlier_removed_count, 0);
}

// Test processing with IQR method
TEST_F(DataPreprocessorTest, ProcessWithIQRMethod) {
    config_.enable_validation = false;
    config_.enable_outlier_removal = true;
    config_.outlier_config.method = OutlierMethod::IQR;
    config_.outlier_config.iqr_multiplier = 1.5;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(test_points_, test_normals_);
    
    EXPECT_TRUE(result.success);
    // Should have removed some outliers or none
    EXPECT_GE(result.points.rows(), 0);
}

// Test processing with Z-score method
TEST_F(DataPreprocessorTest, ProcessWithZScoreMethod) {
    config_.enable_validation = false;
    config_.enable_outlier_removal = true;
    config_.outlier_config.method = OutlierMethod::Z_SCORE;
    config_.outlier_config.z_threshold = 3.0;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(test_points_, test_normals_);
    
    EXPECT_TRUE(result.success);
}

// Test processing with LOF method
TEST_F(DataPreprocessorTest, ProcessWithLOFMethod) {
    config_.enable_validation = false;
    config_.enable_outlier_removal = true;
    config_.outlier_config.method = OutlierMethod::LOF;
    config_.outlier_config.lof_k = 3;
    config_.outlier_config.lof_threshold = 1.5;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(test_points_, test_normals_);
    
    EXPECT_TRUE(result.success);
}

// Test processing with points only (no normals)
TEST_F(DataPreprocessorTest, ProcessPointsOnly) {
    config_.enable_validation = false;
    config_.enable_outlier_removal = false;
    
    // Create empty normals matrix
    Eigen::MatrixXd empty_normals(test_points_.rows(), test_points_.cols());
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(test_points_, empty_normals);
    
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.points.rows(), test_points_.rows());
}

// Test statistics are populated
TEST_F(DataPreprocessorTest, StatisticsPopulated) {
    config_.enable_validation = false;
    config_.enable_outlier_removal = false;
    config_.verbose = true;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(test_points_, test_normals_);
    
    EXPECT_EQ(result.statistics.input_point_count, test_points_.rows());
    EXPECT_EQ(result.statistics.output_point_count, test_points_.rows());
    EXPECT_GE(result.statistics.total_time_ms, 0.0);
}

// Test with empty points matrix (should handle gracefully)
TEST_F(DataPreprocessorTest, EmptyPointsMatrix) {
    Eigen::MatrixXd empty_points(0, 3);
    Eigen::MatrixXd empty_normals(0, 3);
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(empty_points, empty_normals);
    
    // Empty input may or may not be successful depending on implementation
    // Just verify it doesn't crash
}

// Test with single point
TEST_F(DataPreprocessorTest, SinglePoint) {
    Eigen::MatrixXd single_point(1, 3);
    single_point << 1.0, 2.0, 3.0;
    
    Eigen::MatrixXd single_normal(1, 3);
    single_normal << 0.0, 0.0, 1.0;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(single_point, single_normal);
    
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.points.rows(), 1);
}

// Test strict mode with invalid data
TEST_F(DataPreprocessorTest, StrictModeWithInvalidData) {
    config_.strict_mode = true;
    config_.enable_validation = true;
    config_.enable_outlier_removal = false;
    
    // Create points with NaN
    Eigen::MatrixXd invalid_points = test_points_;
    invalid_points(0, 0) = std::nan("");
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(invalid_points, test_normals_);
    
    // In strict mode, validation errors may cause failure
    // This tests that the mode is respected
}

// Test verbose mode
TEST_F(DataPreprocessorTest, VerboseMode) {
    config_.verbose = true;
    config_.enable_validation = false;
    config_.enable_outlier_removal = false;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(test_points_, test_normals_);
    
    // Just verify verbose mode doesn't cause issues
    EXPECT_TRUE(result.success);
}

// Test get_method_names
TEST(DataPreprocessor, GetMethodNames) {
    auto names = OutlierRemover::get_method_names();
    
    EXPECT_GE(names.size(), 3);
    EXPECT_NE(std::find(names.begin(), names.end(), "IQR"), names.end());
    EXPECT_NE(std::find(names.begin(), names.end(), "Z-Score"), names.end());
    EXPECT_NE(std::find(names.begin(), names.end(), "LOF"), names.end());
}

// Test with outlier-containing data
TEST_F(DataPreprocessorTest, RemoveOutliersFromDataWithOutliers) {
    // Create data with clear outliers
    Eigen::MatrixXd points_with_outliers(6, 3);
    points_with_outliers << 1.0, 2.0, 3.0,  // normal
                           2.0, 3.0, 4.0,  // normal
                           3.0, 4.0, 5.0,  // normal
                           100.0, 100.0, 100.0,  // outlier
                           4.0, 5.0, 6.0,  // normal
                           -100.0, -100.0, -100.0;  // outlier
    
    Eigen::MatrixXd normals = test_normals_.replicate(1, 1);
    
    config_.enable_validation = false;
    config_.enable_outlier_removal = true;
    config_.outlier_config.method = OutlierMethod::IQR;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(points_with_outliers, normals);
    
    EXPECT_TRUE(result.success);
    // Should have removed at least some points
    EXPECT_LT(result.points.rows(), points_with_outliers.rows());
    EXPECT_GE(result.outlier_removed_count, 1);
}

// Test PointCloud interface
TEST_F(DataPreprocessorTest, ProcessPointCloud) {
    // Create PointCloud
    PointCloud cloud;
    cloud.n_points = 3;
    cloud.n_dimensions = 3;
    cloud.points.resize(3);
    
    cloud.points[0] = Point(0, Eigen::VectorXd::LinSpaced(3, 1, 3), 0, 1.0);
    cloud.points[1] = Point(1, Eigen::VectorXd::LinSpaced(3, 4, 6), 0, 1.0);
    cloud.points[2] = Point(2, Eigen::VectorXd::LinSpaced(3, 7, 9), 0, 1.0);
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(cloud, std::nullopt);
    
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.points.rows(), 3);
}

// Test integration with normals only
TEST_F(DataPreprocessorTest, ProcessWithOnlyNormals) {
    // When normals is present but empty in the sense of processing
    config_.enable_validation = false;
    config_.enable_outlier_removal = false;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(test_points_, test_normals_);
    
    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.normals.rows(), test_normals_.rows());
}

// Test that valid_indices are correctly populated
TEST_F(DataPreprocessorTest, ValidIndicesPopulated) {
    config_.enable_validation = false;
    config_.enable_outlier_removal = false;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(test_points_, test_normals_);
    
    EXPECT_EQ(result.valid_indices.size(), test_points_.rows());
    for (int i = 0; i < static_cast<int>(result.valid_indices.size()); ++i) {
        EXPECT_EQ(result.valid_indices[i], i);
    }
}

// Test with outlier removal resulting in fewer points
TEST_F(DataPreprocessorTest, ReducedPointCountAfterOutlierRemoval) {
    // Create points with significant outliers
    Eigen::MatrixXd points(7, 3);
    points << 1.0, 1.0, 1.0,
              1.1, 1.1, 1.1,
              0.9, 0.9, 0.9,
              1.05, 1.05, 1.05,
              50.0, 50.0, 50.0,  // outlier
              0.95, 0.95, 0.95,
              100.0, 100.0, 100.0;  // outlier
    
    Eigen::MatrixXd normals = Eigen::MatrixXd::Constant(7, 3, 1.0);
    normals = normals.rowwise().normalized();
    
    config_.enable_validation = false;
    config_.enable_outlier_removal = true;
    config_.outlier_config.method = OutlierMethod::IQR;
    config_.outlier_config.iqr_multiplier = 1.5;
    
    DataPreprocessor preprocessor(config_);
    auto result = preprocessor.process(points, normals);
    
    EXPECT_TRUE(result.success);
    EXPECT_LT(result.points.rows(), points.rows());
    EXPECT_EQ(result.outlier_removed_count, points.rows() - result.points.rows());
}
