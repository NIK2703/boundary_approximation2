#include <gtest/gtest.h>
#include "data_loading/input_data_loader.hpp"
#include "data_loading/data_validator.hpp"
#include <fstream>
#include <filesystem>

namespace fs = std::filesystem;

class InputDataLoaderTest : public ::testing::Test {
protected:
    void SetUp() override {
        // Установка уровня логирования в DEBUG для тестов
        Logger::instance().set_level(Logger::Level::DEBUG);
    }

    void TearDown() override {
    }
};

// Тест успешной загрузки корректных данных
TEST_F(InputDataLoaderTest, LoadValidData) {
    std::string config_path = "tests/data/valid_config.yaml";

    // Проверка существования файлов
    ASSERT_TRUE(fs::exists(config_path)) << "Config file not found: " << config_path;

    InputDataLoader loader(config_path, ErrorHandlingPolicy::STRICT);

    // Загрузка
    EXPECT_NO_THROW({
        LoadedData data = loader.load();

        // Проверка конфигурации
        EXPECT_EQ(data.config.n_dimensions, 3);
        EXPECT_EQ(data.config.step1.clustering_method, "dbscan");
        EXPECT_FLOAT_EQ(data.config.step1.dbscan_eps, 0.3f);

        // Проверка точек
        EXPECT_GT(data.points.n_points, 0);
        EXPECT_EQ(data.points.n_dimensions, 3);
        EXPECT_FALSE(data.points.points.empty());

        // Проверка нормалей
        EXPECT_TRUE(data.normals.has_value());
        EXPECT_EQ(data.normals->n_points, data.points.n_points);

        // Проверка tolerance zones
        EXPECT_FALSE(data.tolerance_zones.empty());

        // Проверка metadata
        EXPECT_TRUE(data.metadata.has_value());
        EXPECT_EQ(data.metadata->n_dimensions, 3);

        // Проверка валидации
        EXPECT_TRUE(loader.is_valid());
        EXPECT_TRUE(loader.validation_issues().empty());
    });
}

// Тест загрузки без нормалей
TEST_F(InputDataLoaderTest, LoadWithoutNormals) {
    // Создадим временный конфиг без нормалей
    std::string temp_config = "tests/data/temp_no_normals.yaml";
    {
        std::ofstream file(temp_config);
        file << "pipeline:\n";
        file << "  n_dimensions: 2\n";
        file << "step1:\n";
        file << "  clustering:\n";
        file << "    method: kmeans\n";
        file << "    k: 3\n";
        file << "  axes:\n";
        file << "    method: variance\n";
        file << "step2:\n";
        file << "  lambda: 1.0\n";
        file << "  mu: 1.0\n";
        file << "step3:\n";
        file << "  remove_parallel: true\n";
        file << "  merge_similar: true\n";
        file << "  remove_sparse: true\n";
        file << "  check_consistency: true\n";
        file << "step4:\n";
        file << "  strict_mode: false\n";
        file << "input_files:\n";
        file << "  points: tests/data/points_small.csv\n";
        file << "output_files:\n";
        file << "  graph: output/test.bin\n";
        file << "  identification_api: output/test_api.bin\n";
    }

    ASSERT_TRUE(fs::exists(temp_config));

    InputDataLoader loader(temp_config);
    LoadedData data = loader.load();

    EXPECT_EQ(data.config.n_dimensions, 2);
    EXPECT_FALSE(data.normals.has_value());
    EXPECT_TRUE(loader.is_valid());

    // Удаление временного файла
    fs::remove(temp_config);
}

// Тест загрузки без tolerance zones
TEST_F(InputDataLoaderTest, LoadWithoutToleranceZones) {
    std::string temp_config = "tests/data/temp_no_tol.yaml";
    {
        std::ofstream file(temp_config);
        file << "pipeline:\n";
        file << "  n_dimensions: 2\n";
        file << "step1:\n";
        file << "  clustering:\n";
        file << "    method: kmeans\n";
        file << "    k: 3\n";
        file << "  axes:\n";
        file << "    method: variance\n";
        file << "step2:\n";
        file << "  lambda: 1.0\n";
        file << "  mu: 1.0\n";
        file << "step3:\n";
        file << "  remove_parallel: true\n";
        file << "  merge_similar: true\n";
        file << "  remove_sparse: true\n";
        file << "  check_consistency: true\n";
        file << "step4:\n";
        file << "  strict_mode: false\n";
        file << "input_files:\n";
        file << "  points: tests/data/points_small.csv\n";
        file << "output_files:\n";
        file << "  graph: output/test.bin\n";
        file << "  identification_api: output/test_api.bin\n";
    }

    ASSERT_TRUE(fs::exists(temp_config));

    InputDataLoader loader(temp_config);
    LoadedData data = loader.load();

    EXPECT_TRUE(data.tolerance_zones.empty());
    EXPECT_TRUE(loader.is_valid());

    fs::remove(temp_config);
}

// Тест ошибки: отсутствующий файл конфигурации
TEST_F(InputDataLoaderTest, MissingConfigFile) {
    EXPECT_THROW({
        InputDataLoader loader("nonexistent.yaml");
        loader.load();
    }, FileNotFoundError);
}

// Тест ошибки: отсутствует обязательная колонка в points.csv
TEST_F(InputDataLoaderTest, MissingRequiredColumn) {
    std::string temp_config = "tests/data/temp_bad_points.yaml";
    {
        std::ofstream file(temp_config);
        file << "pipeline:\n";
        file << "  n_dimensions: 3\n";
        file << "step1:\n";
        file << "  clustering:\n";
        file << "    method: dbscan\n";
        file << "    eps: 0.3\n";
        file << "    min_samples: 5\n";
        file << "  axes:\n";
        file << "    method: conditional_variance\n";
        file << "step2:\n";
        file << "  lambda: 1.0\n";
        file << "  mu: 1.0\n";
        file << "step3:\n";
        file << "  remove_parallel: true\n";
        file << "  merge_similar: true\n";
        file << "  remove_sparse: true\n";
        file << "  check_consistency: true\n";
        file << "step4:\n";
        file << "  strict_mode: false\n";
        file << "input_files:\n";
        file << "  points: tests/data/points_small.csv\n";
        file << "output_files:\n";
        file << "  graph: output/test.bin\n";
        file << "  identification_api: output/test_api.bin\n";
    }

    // Создаём points.csv с отсутствующей колонкой x1
    std::string temp_points = "tests/data/bad_points.csv";
    {
        std::ofstream file(temp_points);
        file << "id,x2,x3,cluster_id,weight\n";
        file << "0,1.2,3.4,0.8,0,1.0\n";
    }

    // Модифицируем конфиг на использование bad_points.csv
    {
        std::ifstream in(temp_config);
        std::string content((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
        in.close();
        std::ofstream out(temp_config);
        // "points_small.csv" имеет длину 16 символов, а не 17
        out << content.replace(content.find("points_small.csv"), 16, "bad_points.csv");
    }

    ASSERT_TRUE(fs::exists(temp_config));
    ASSERT_TRUE(fs::exists(temp_points));

    InputDataLoader loader(temp_config);
    EXPECT_THROW({
        loader.load();
    }, DataFormatError);

    // Очистка
    fs::remove(temp_config);
    fs::remove(temp_points);
}

// Тест валидации: неверная размерность
TEST_F(InputDataLoaderTest, DimensionMismatch) {
    std::string temp_config = "tests/data/temp_dim_mismatch.yaml";
    {
        std::ofstream file(temp_config);
        file << "pipeline:\n";
        file << "  n_dimensions: 5\n";  // Конфиг ожидает 5D
        file << "step1:\n";
        file << "  clustering:\n";
        file << "    method: dbscan\n";
        file << "    eps: 0.3\n";
        file << "    min_samples: 5\n";
        file << "  axes:\n";
        file << "    method: conditional_variance\n";
        file << "step2:\n";
        file << "  lambda: 1.0\n";
        file << "  mu: 1.0\n";
        file << "step3:\n";
        file << "  remove_parallel: true\n";
        file << "  merge_similar: true\n";
        file << "  remove_sparse: true\n";
        file << "  check_consistency: true\n";
        file << "step4:\n";
        file << "  strict_mode: false\n";
        file << "input_files:\n";
        file << "  points: tests/data/points_small.csv\n";  // а файл 3D
        file << "output_files:\n";
        file << "  graph: output/test.bin\n";
        file << "  identification_api: output/test_api.bin\n";
    }

    ASSERT_TRUE(fs::exists(temp_config));

    InputDataLoader loader(temp_config);
    LoadedData data = loader.load();

    // Должна быть ошибка валидации
    EXPECT_FALSE(loader.is_valid());
    bool has_dimension_error = false;
    for (const auto& issue : loader.validation_issues()) {
        if (issue.message.find("dimension") != std::string::npos ||
            issue.message.find("Dimension") != std::string::npos) {
            has_dimension_error = true;
            break;
        }
    }
    EXPECT_TRUE(has_dimension_error);

    fs::remove(temp_config);
}

// Тест политики обработки ошибок: TOLERANT
TEST_F(InputDataLoaderTest, TolerantPolicy) {
    // Создадим конфиг с невалидными данными (например, не нормализованные нормали)
    std::string temp_config = "tests/data/temp_tolerant.yaml";
    {
        std::ofstream file(temp_config);
        file << "pipeline:\n";
        file << "  n_dimensions: 3\n";
        file << "  error_policy: tolerant\n";
        file << "step1:\n";
        file << "  clustering:\n";
        file << "    method: dbscan\n";
        file << "    eps: 0.3\n";
        file << "    min_samples: 5\n";
        file << "  axes:\n";
        file << "    method: conditional_variance\n";
        file << "step2:\n";
        file << "  lambda: 1.0\n";
        file << "  mu: 1.0\n";
        file << "step3:\n";
        file << "  remove_parallel: true\n";
        file << "  merge_similar: true\n";
        file << "  remove_sparse: true\n";
        file << "  check_consistency: true\n";
        file << "step4:\n";
        file << "  strict_mode: false\n";
        file << "input_files:\n";
        file << "  points: tests/data/points_small.csv\n";
        file << "  normals: tests/data/bad_normals.csv\n";
        file << "output_files:\n";
        file << "  graph: output/test.bin\n";
        file << "  identification_api: output/test_api.bin\n";
    }

    // Создаём normals.csv с не нормализованными векторами
    std::string bad_normals = "tests/data/bad_normals.csv";
    {
        std::ofstream file(bad_normals);
        file << "point_id,nx,ny,nz,confidence\n";
        file << "0,1.0,0.0,0.0,0.95\n";  // нормализован
        file << "1,2.0,0.0,0.0,0.94\n";  // не нормализован (длина 2)
    }

    ASSERT_TRUE(fs::exists(temp_config));
    ASSERT_TRUE(fs::exists(bad_normals));

    InputDataLoader loader(temp_config, ErrorHandlingPolicy::TOLERANT);
    EXPECT_NO_THROW({
        LoadedData data = loader.load();
        // В TOLERANT режиме не нормализованные нормали будут автоматически нормализованы
        EXPECT_TRUE(data.normals.has_value());
    });

    fs::remove(temp_config);
    fs::remove(bad_normals);
}

// Тест политики обработки ошибок: STRICT
TEST_F(InputDataLoaderTest, StrictPolicy) {
    std::string temp_config = "tests/data/temp_strict.yaml";
    {
        std::ofstream file(temp_config);
        file << "pipeline:\n";
        file << "  n_dimensions: 3\n";
        file << "  error_policy: strict\n";
        file << "step1:\n";
        file << "  clustering:\n";
        file << "    method: dbscan\n";
        file << "    eps: 0.3\n";
        file << "    min_samples: 5\n";
        file << "  axes:\n";
        file << "    method: conditional_variance\n";
        file << "step2:\n";
        file << "  lambda: 1.0\n";
        file << "  mu: 1.0\n";
        file << "step3:\n";
        file << "  remove_parallel: true\n";
        file << "  merge_similar: true\n";
        file << "  remove_sparse: true\n";
        file << "  check_consistency: true\n";
        file << "step4:\n";
        file << "  strict_mode: false\n";
        file << "input_files:\n";
        file << "  points: tests/data/points_small.csv\n";
        file << "  normals: tests/data/bad_normals.csv\n";
        file << "output_files:\n";
        file << "  graph: output/test.bin\n";
        file << "  identification_api: output/test_api.bin\n";
    }

    // Создаём normals.csv с не нормализованными векторами (тот же файл, что и в TolerantPolicy)
    std::string bad_normals = "tests/data/bad_normals.csv";
    {
        std::ofstream file(bad_normals);
        file << "point_id,nx,ny,nz,confidence\n";
        file << "0,1.0,0.0,0.0,0.95\n";  // нормализован
        file << "1,2.0,0.0,0.0,0.94\n";  // не нормализован (длина 2)
    }

    ASSERT_TRUE(fs::exists(temp_config));
    ASSERT_TRUE(fs::exists(bad_normals));

    InputDataLoader loader(temp_config, ErrorHandlingPolicy::STRICT);
    EXPECT_THROW({
        loader.load();
    }, DataFormatError);

    // Очистка
    fs::remove(temp_config);
    fs::remove(bad_normals);
}

// Тест DataValidator::validate_points (без фикстуры)
TEST(DataValidatorTest_NoFixture, ValidatePoints) {
    PipelineConfig config;
    config.n_dimensions = 3;
    config.step3.min_points = 3;

    PointCloud points;
    points.n_dimensions = 3;
    points.n_points = 3;
    points.points = {
        Point(0, Eigen::Vector3d(1.0, 2.0, 3.0), 0, 1.0),
        Point(1, Eigen::Vector3d(4.0, 5.0, 6.0), 0, 1.0),
        Point(2, Eigen::Vector3d(7.0, 8.0, 9.0), 1, 1.0)
    };
    for (size_t i = 0; i < points.points.size(); ++i) {
        points.id_to_index[points.points[i].id] = i;
    }

    auto issues = DataValidator::validate_points(config, points);
    EXPECT_TRUE(issues.empty());
}

// Тест DataValidator::validate_points с ошибками (без фикстуры)
TEST(DataValidatorTest_NoFixture, ValidatePointsWithErrors) {
    PipelineConfig config;
    config.n_dimensions = 3;
    config.step3.min_points = 3;

    PointCloud points;
    points.n_dimensions = 3;
    points.n_points = 2;  // Меньше min_points
    points.points = {
        Point(0, Eigen::Vector3d(1.0, 2.0, std::numeric_limits<double>::quiet_NaN()), 0, 1.0),
        Point(1, Eigen::Vector3d(4.0, 5.0, 6.0), 0, -1.0)  // отрицательный вес
    };
    for (size_t i = 0; i < points.points.size(); ++i) {
        points.id_to_index[points.points[i].id] = i;
    }

    auto issues = DataValidator::validate_points(config, points);
    EXPECT_FALSE(issues.empty());
    // Должны быть ошибки: NaN, отрицательный вес, недостаточно точек в кластере
}

