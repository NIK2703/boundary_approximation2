#include <gtest/gtest.h>
#include "data_loading/data_validator.hpp"
#include "data_loading/types.hpp"

class DataValidatorTest : public ::testing::Test {
protected:
    void SetUp() override {
        config.n_dimensions = 3;
        config.step1.clustering_method = "dbscan";
        config.step1.dbscan_eps = 0.3f;
        config.step1.dbscan_min_samples = 5;
        config.step1.axes_method = "conditional_variance";
        config.step1.axes_bins = 10;
        config.step2.lambda = 1.0f;
        config.step2.mu = 1.0f;
        config.step2.max_attempts = 3;
        config.step2.max_degree = 4;
        config.step2.max_rbf_centers = 30;
        config.step2.tolerance = 1e-3f;
        config.step3.remove_parallel = true;
        config.step3.merge_similar = true;
        config.step3.remove_sparse = true;
        config.step3.min_points = 3;
        config.step3.check_consistency = true;
        config.step3.similarity_tolerance = 1e-4f;
        config.step3.consistency_tolerance = 1e-3f;
        config.step4.strict_mode = false;
        config.step4.boundary_tolerance = 1e-6f;
        config.step4.k_blurred = 0.1f;
        config.k_blurred_check.enabled = true;
        config.k_blurred_check.k_value = 0.1f;
    }

    PipelineConfig config;
    PointCloud points;
    std::optional<NormalCloud> normals;
    std::vector<ToleranceZone> tolerance_zones;
};

// Тест валидных данных
TEST_F(DataValidatorTest, ValidData) {
    // Создание точек
    points.n_dimensions = 3;
    points.n_points = 6;
    points.points = {
        Point(0, Eigen::Vector3d(1.0, 2.0, 3.0), 0, 1.0),
        Point(1, Eigen::Vector3d(1.1, 2.1, 3.1), 0, 1.0),
        Point(2, Eigen::Vector3d(1.2, 2.2, 3.2), 0, 1.0),
        Point(3, Eigen::Vector3d(4.0, 5.0, 6.0), 1, 1.0),
        Point(4, Eigen::Vector3d(4.1, 5.1, 6.1), 1, 1.0),
        Point(5, Eigen::Vector3d(4.2, 5.2, 6.2), 1, 1.0)
    };
    for (size_t i = 0; i < points.points.size(); ++i) {
        points.id_to_index[points.points[i].id] = i;
    }

    auto issues = DataValidator::validate_all(config, points, normals, tolerance_zones);
    EXPECT_TRUE(issues.empty());
}

// Тест NaN в координатах
TEST_F(DataValidatorTest, NaNInCoordinates) {
    points.n_dimensions = 3;
    points.n_points = 1;
    points.points = {
        Point(0, Eigen::Vector3d(1.0, std::numeric_limits<double>::quiet_NaN(), 3.0), 0, 1.0)
    };
    points.id_to_index[0] = 0;

    auto issues = DataValidator::validate_points(config, points);
    EXPECT_FALSE(issues.empty());
    bool has_nan_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("NaN") != std::string::npos) {
            has_nan_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_nan_error);
}

// Тест бесконечных значений в координатах
TEST_F(DataValidatorTest, InfiniteCoordinates) {
    points.n_dimensions = 3;
    points.n_points = 1;
    points.points = {
        Point(0, Eigen::Vector3d(1.0, std::numeric_limits<double>::infinity(), 3.0), 0, 1.0)
    };
    points.id_to_index[0] = 0;

    auto issues = DataValidator::validate_points(config, points);
    EXPECT_FALSE(issues.empty());
    bool has_inf_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("Infinite") != std::string::npos) {
            has_inf_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_inf_error);
}

// Тест дубликатов ID
TEST_F(DataValidatorTest, DuplicatePointIds) {
    points.n_dimensions = 3;
    points.n_points = 2;
    points.points = {
        Point(0, Eigen::Vector3d(1.0, 2.0, 3.0), 0, 1.0),
        Point(0, Eigen::Vector3d(4.0, 5.0, 6.0), 1, 1.0)  // тот же ID
    };
    points.id_to_index[0] = 0;  // только первый добавлен

    auto issues = DataValidator::validate_points(config, points);
    EXPECT_FALSE(issues.empty());
    bool has_dup_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("Duplicate") != std::string::npos) {
            has_dup_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_dup_error);
}

// Тест отрицательного веса
TEST_F(DataValidatorTest, NegativeWeight) {
    points.n_dimensions = 3;
    points.n_points = 1;
    points.points = {
        Point(0, Eigen::Vector3d(1.0, 2.0, 3.0), 0, -1.0)
    };
    points.id_to_index[0] = 0;

    auto issues = DataValidator::validate_points(config, points);
    EXPECT_FALSE(issues.empty());
    bool has_weight_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("weight") != std::string::npos) {
            has_weight_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_weight_error);
}

// Тест слишком маленького кластера
TEST_F(DataValidatorTest, SmallCluster) {
    points.n_dimensions = 3;
    points.n_points = 2;
    points.points = {
        Point(0, Eigen::Vector3d(1.0, 2.0, 3.0), 0, 1.0),
        Point(1, Eigen::Vector3d(4.0, 5.0, 6.0), 0, 1.0)
    };
    for (size_t i = 0; i < points.points.size(); ++i) {
        points.id_to_index[points.points[i].id] = i;
    }

    // config.step3.min_points = 3, а в кластере только 2 точки
    auto issues = DataValidator::validate_points(config, points);
    EXPECT_FALSE(issues.empty());
    bool has_cluster_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("too few points") != std::string::npos) {
            has_cluster_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_cluster_error);
}

// Тест валидации нормалей - не нормализованный вектор
TEST_F(DataValidatorTest, NonNormalizedNormal) {
    NormalCloud normals_cloud;
    normals_cloud.n_dimensions = 3;
    normals_cloud.n_points = 1;
    normals_cloud.normals = { Eigen::Vector3d(2.0, 0.0, 0.0) };  // длина 2
    normals_cloud.confidence = { 1.0 };

    auto issues = DataValidator::validate_normals(config, points, normals_cloud);
    EXPECT_FALSE(issues.empty());
    bool has_norm_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("not normalized") != std::string::npos) {
            has_norm_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_norm_error);
}

// Тест валидации нормалей - нулевой вектор
TEST_F(DataValidatorTest, ZeroNormal) {
    NormalCloud normals_cloud;
    normals_cloud.n_dimensions = 3;
    normals_cloud.n_points = 1;
    normals_cloud.normals = { Eigen::Vector3d(0.0, 0.0, 0.0) };
    normals_cloud.confidence = { 1.0 };

    auto issues = DataValidator::validate_normals(config, points, normals_cloud);
    EXPECT_FALSE(issues.empty());
    bool has_zero_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("Zero normal") != std::string::npos) {
            has_zero_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_zero_error);
}

// Тест валидации нормалей - неверное количество
TEST_F(DataValidatorTest, NormalsCountMismatch) {
    NormalCloud normals_cloud;
    normals_cloud.n_dimensions = 3;
    normals_cloud.n_points = 10;  // 10 нормалей, но точек 0
    normals_cloud.normals.resize(10);
    normals_cloud.confidence.resize(10, 1.0);

    auto issues = DataValidator::validate_normals(config, points, normals_cloud);
    EXPECT_FALSE(issues.empty());
    bool has_count_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("count mismatch") != std::string::npos) {
            has_count_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_count_error);
}

// Тест валидации tolerance zones - отрицательный радиус
TEST_F(DataValidatorTest, NegativeRadius) {
    tolerance_zones = {
        {0, 0, 1, -0.5, std::nullopt}
    };

    auto issues = DataValidator::validate_tolerance_zones(config, points, tolerance_zones);
    EXPECT_FALSE(issues.empty());
    bool has_radius_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("radius") != std::string::npos && issue.severity == DataValidator::ValidationResult::ERROR) {
            has_radius_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_radius_error);
}

// Тест валидации tolerance zones - несуществующий кластер
TEST_F(DataValidatorTest, NonExistentCluster) {
    tolerance_zones = {
        {0, 0, 99, 0.15, std::nullopt}  // кластер 99 не существует
    };

    auto issues = DataValidator::validate_tolerance_zones(config, points, tolerance_zones);
    EXPECT_FALSE(issues.empty());
    bool has_cluster_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("does not exist") != std::string::npos) {
            has_cluster_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_cluster_error);
}

// Тест валидации tolerance zones - дубликат boundary_id
TEST_F(DataValidatorTest, DuplicateBoundaryId) {
    tolerance_zones = {
        {0, 0, 1, 0.15, std::nullopt},
        {0, 1, 2, 0.12, std::nullopt}  // тот же boundary_id
    };

    auto issues = DataValidator::validate_tolerance_zones(config, points, tolerance_zones);
    EXPECT_FALSE(issues.empty());
    bool has_dup_error = false;
    for (const auto& issue : issues) {
        if (issue.message.find("Duplicate boundary_id") != std::string::npos) {
            has_dup_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_dup_error);
}

// Тест is_normalized
TEST_F(DataValidatorTest, IsNormalized) {
    Eigen::VectorXd v1(3);
    v1 << 1.0, 0.0, 0.0;
    EXPECT_TRUE(DataValidator::is_normalized(v1, 1e-6));

    Eigen::VectorXd v2(3);
    v2 << 1.0, 1.0, 0.0;
    EXPECT_FALSE(DataValidator::is_normalized(v2, 1e-6));

    Eigen::VectorXd v3(3);
    v3 << 0.6, 0.8, 0.0;
    EXPECT_TRUE(DataValidator::is_normalized(v3, 1e-6));
}
