/**
 * @file test_cuda_preprocessor_integration.cpp
 * @brief Integration test for CUDA preprocessor with Step 1.1
 */

#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <random>

#include "data_loading/data_preprocessor.hpp"
#include "cuda/cuda_preprocessor.hpp"

using namespace data_loading;

class CudaPreprocessorIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Check GPU availability
        gpu_available_ = cuda_preprocessing::CudaPreprocessor::is_gpu_available();
    }
    
    bool gpu_available_ = false;
};

// Test that CUDA preprocessor produces similar results to CPU preprocessor
TEST_F(CudaPreprocessorIntegrationTest, CudaVsCpuPreprocessing) {
    if (!gpu_available_) {
        GTEST_SKIP() << "GPU not available";
    }
    
    const int n_points = 1000;
    const int n_dimensions = 3;
    
    // Generate test data with some outliers
    Eigen::MatrixXd points(n_points, n_dimensions);
    Eigen::MatrixXd normals(n_points, n_dimensions);
    
    std::mt19937 rng(42);
    std::normal_distribution<double> point_dist(5.0, 1.0);
    std::normal_distribution<double> normal_dist(0.0, 1.0);
    
    for (int i = 0; i < n_points; ++i) {
        for (int d = 0; d < n_dimensions; ++d) {
            points(i, d) = point_dist(rng);
            normals(i, d) = normal_dist(rng);
        }
    }
    
    // Add outliers
    points(0, 0) = 20.0;
    points(1, 0) = -20.0;
    points(2, 0) = 25.0;
    
    // Normalize normals
    for (int i = 0; i < n_points; ++i) {
        Eigen::Vector3d n = normals.row(i);
        double len = n.norm();
        if (len > 0) {
            normals.row(i) = n / len;
        }
    }
    
    // CPU preprocessing
    DataPreprocessorConfig cpu_config;
    cpu_config.enable_validation = true;
    cpu_config.enable_outlier_removal = true;
    cpu_config.outlier_config.method = OutlierMethod::IQR;
    cpu_config.outlier_config.iqr_multiplier = 1.5;
    cpu_config.verbose = false;
    
    DataPreprocessor cpu_preprocessor(cpu_config);
    PreprocessingResult cpu_result = cpu_preprocessor.process(points, normals);
    
    ASSERT_TRUE(cpu_result.success) << "CPU preprocessing failed: " << cpu_result.error_message;
    
    // CUDA preprocessing
    cuda_preprocessing::CudaPreprocessorConfig cuda_config;
    cuda_config.use_gpu = true;
    cuda_config.iqr_multiplier = 1.5;
    cuda_config.validate_nan_inf = true;
    cuda_config.remove_outliers = true;
    
    cuda_preprocessing::CudaPreprocessor cuda_preprocessor(cuda_config);
    auto cuda_result = cuda_preprocessor.process(points, normals);
    
    ASSERT_TRUE(cuda_result.success) << "CUDA preprocessing failed: " << cuda_result.error_message;
    
    // Compare results - CUDA should remove at least as many outliers as CPU
    // (or similar count within tolerance)
    std::cout << "CPU: input=" << cpu_result.statistics.input_point_count 
              << ", output=" << cpu_result.statistics.output_point_count
              << ", removed=" << cpu_result.statistics.removed_by_outliers << std::endl;
    std::cout << "CUDA: input=" << cuda_result.input_count 
              << ", output=" << cuda_result.output_count
              << ", outliers=" << cuda_result.outlier_count << std::endl;
    
    // Both should have removed similar number of outliers
    // (due to IQR calculation, both should remove same extreme outliers)
    EXPECT_EQ(cpu_result.outlier_removed_count, cuda_result.outlier_count) 
        << "CPU and CUDA should remove same number of outliers";
    
    // Both should have processed all points successfully
    EXPECT_EQ(cpu_result.statistics.output_point_count, cuda_result.output_count)
        << "CPU and CUDA should produce same output count";
    
    std::cout << "CUDA preprocessing time: " << cuda_result.preprocessing_time_ms << " ms" << std::endl;
}

// Test CUDA preprocessor with NaN/Inf values
TEST_F(CudaPreprocessorIntegrationTest, HandleNaNInf) {
    if (!gpu_available_) {
        GTEST_SKIP() << "GPU not available";
    }
    
    const int n_points = 100;
    const int n_dimensions = 3;
    
    Eigen::MatrixXd points(n_points, n_dimensions);
    Eigen::MatrixXd normals(n_points, n_dimensions);
    
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> dist(0.0, 10.0);
    
    for (int i = 0; i < n_points; ++i) {
        for (int d = 0; d < n_dimensions; ++d) {
            points(i, d) = dist(rng);
            normals(i, d) = dist(rng);
        }
    }
    
    // Add NaN and Inf
    points(0, 0) = std::nan("");
    points(1, 1) = std::numeric_limits<double>::infinity();
    points(2, 2) = -std::numeric_limits<double>::infinity();
    
    cuda_preprocessing::CudaPreprocessorConfig config;
    config.use_gpu = true;
    config.validate_nan_inf = true;
    config.remove_outliers = false;
    
    cuda_preprocessing::CudaPreprocessor preprocessor(config);
    auto result = preprocessor.process(points, normals);
    
    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.nan_inf_count, 3) << "Should detect 3 NaN/Inf values";
    EXPECT_EQ(result.output_count, 97) << "Should remove 3 invalid points";
    
    std::cout << "NaN/Inf test: detected " << result.nan_inf_count 
              << " invalid points" << std::endl;
}

// Test CUDA preprocessor performance
TEST_F(CudaPreprocessorIntegrationTest, PerformanceTest) {
    if (!gpu_available_) {
        GTEST_SKIP() << "GPU not available";
    }
    
    const int n_points = 100000;
    const int n_dimensions = 3;
    
    Eigen::MatrixXd points(n_points, n_dimensions);
    Eigen::MatrixXd normals(n_points, n_dimensions);
    
    std::mt19937 rng(42);
    std::normal_distribution<double> point_dist(5.0, 1.0);
    std::normal_distribution<double> normal_dist(0.0, 1.0);
    
    for (int i = 0; i < n_points; ++i) {
        for (int d = 0; d < n_dimensions; ++d) {
            points(i, d) = point_dist(rng);
            normals(i, d) = normal_dist(rng);
        }
    }
    
    // Add outliers
    points(0, 0) = 20.0;
    points(1, 0) = -20.0;
    points(1000, 0) = 25.0;
    
    cuda_preprocessing::CudaPreprocessorConfig config;
    config.use_gpu = true;
    config.iqr_multiplier = 1.5;
    config.validate_nan_inf = true;
    config.remove_outliers = true;
    
    cuda_preprocessing::CudaPreprocessor preprocessor(config);
    auto result = preprocessor.process(points, normals);
    
    ASSERT_TRUE(result.success);
    
    std::cout << "Performance test (n=" << n_points << "):" << std::endl;
    std::cout << "  Input: " << result.input_count << " points" << std::endl;
    std::cout << "  Output: " << result.output_count << " points" << std::endl;
    std::cout << "  Removed: " << (result.input_count - result.output_count) << std::endl;
    std::cout << "  NaN/Inf: " << result.nan_inf_count << std::endl;
    std::cout << "  Outliers: " << result.outlier_count << std::endl;
    std::cout << "  GPU Time: " << result.preprocessing_time_ms << " ms" << std::endl;
    
    // Should complete in reasonable time (< 100ms for this size)
    EXPECT_LT(result.preprocessing_time_ms, 100.0) 
        << "CUDA preprocessing should be fast";
}

// Test device info
TEST_F(CudaPreprocessorIntegrationTest, DeviceInfo) {
    if (!gpu_available_) {
        GTEST_SKIP() << "GPU not available";
    }
    
    std::string device_name = cuda_preprocessing::CudaPreprocessor::get_device_name();
    std::cout << "GPU Device: " << device_name << std::endl;
    
    EXPECT_FALSE(device_name.empty()) << "Should have a device name";
    EXPECT_TRUE(device_name.find("NVIDIA") != std::string::npos || 
                device_name.find("GeForce") != std::string::npos)
        << "Device name should contain NVIDIA/GeForce";
}

