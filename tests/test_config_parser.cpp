#include <gtest/gtest.h>
#include "data_loading/config_parser.hpp"
#include <fstream>
#include <filesystem>

namespace fs = std::filesystem;

class ConfigParserTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// Тест успешного парсинга корректного конфига
TEST_F(ConfigParserTest, ParseValidConfig) {
    std::string config_path = "tests/data/valid_config.yaml";
    ASSERT_TRUE(fs::exists(config_path));

    ConfigParser parser(config_path);
    PipelineConfig config = parser.parse();

    EXPECT_EQ(config.n_dimensions, 3);
    EXPECT_EQ(config.random_seed, 12345);
    EXPECT_EQ(config.checkpoint_dir, "./checkpoints");
    EXPECT_FALSE(config.resume);
    EXPECT_EQ(config.error_policy, ErrorHandlingPolicy::TOLERANT);
    EXPECT_EQ(config.log_level, LogLevel::INFO);

    // Step1
    EXPECT_EQ(config.step1.clustering_method, "dbscan");
    EXPECT_FLOAT_EQ(config.step1.dbscan_eps, 0.3f);
    EXPECT_EQ(config.step1.dbscan_min_samples, 5);
    EXPECT_EQ(config.step1.axes_method, "conditional_variance");
    EXPECT_EQ(config.step1.axes_bins, 10);
    EXPECT_TRUE(config.step1.axes_validation);
    EXPECT_FLOAT_EQ(config.step1.axes_validation_tolerance, 1e-6f);

    // Step2
    EXPECT_FLOAT_EQ(config.step2.lambda, 1.0f);
    EXPECT_FLOAT_EQ(config.step2.mu, 1.5f);
    EXPECT_EQ(config.step2.max_attempts, 3);
    EXPECT_TRUE(config.step2.auto_select_type);
    EXPECT_EQ(config.step2.max_degree, 4);
    EXPECT_EQ(config.step2.max_rbf_centers, 30);
    EXPECT_FLOAT_EQ(config.step2.tolerance, 1e-3f);
    EXPECT_EQ(config.step2.approximation_types.size(), 2u);

    // Step3
    EXPECT_TRUE(config.step3.remove_parallel);
    EXPECT_TRUE(config.step3.merge_similar);
    EXPECT_FLOAT_EQ(config.step3.similarity_tolerance, 1e-4f);
    EXPECT_TRUE(config.step3.remove_sparse);
    EXPECT_EQ(config.step3.min_points, 3);
    EXPECT_TRUE(config.step3.check_consistency);
    EXPECT_FLOAT_EQ(config.step3.consistency_tolerance, 1e-3f);

    // Step4
    EXPECT_FALSE(config.step4.strict_mode);
    EXPECT_FLOAT_EQ(config.step4.boundary_tolerance, 1e-6f);
    EXPECT_FLOAT_EQ(config.step4.k_blurred, 0.1f);

    // K-blurred check
    EXPECT_TRUE(config.k_blurred_check.enabled);
    EXPECT_FLOAT_EQ(config.k_blurred_check.k_value, 0.1f);
    EXPECT_TRUE(config.k_blurred_check.quick_identification);
    EXPECT_EQ(config.k_blurred_check.fail_action, "warn");

    // Input files
    EXPECT_FALSE(config.input_files.points.empty());
    EXPECT_FALSE(config.input_files.normals.empty());
    EXPECT_FALSE(config.input_files.tolerance_zones.empty());
    EXPECT_FALSE(config.input_files.metadata.empty());

    // Output files
    EXPECT_FALSE(config.output_files.graph.empty());
    EXPECT_FALSE(config.output_files.identification_api.empty());
}

// Тест отсутствующего обязательного поля
TEST_F(ConfigParserTest, MissingRequiredField) {
    std::string temp_config = "tests/data/temp_missing_field.yaml";
    {
        std::ofstream file(temp_config);
        file << "pipeline:\n";
        file << "  n_dimensions: 3\n";
        // step1 отсутствует
    }

    ASSERT_TRUE(fs::exists(temp_config));

    ConfigParser parser(temp_config);
    EXPECT_THROW(parser.parse(), YamlParseError);

    fs::remove(temp_config);
}

// Тест неверного типа данных
TEST_F(ConfigParserTest, InvalidDataType) {
    std::string temp_config = "tests/data/temp_invalid_type.yaml";
    {
        std::ofstream file(temp_config);
        file << "pipeline:\n";
        file << "  n_dimensions: three\n";  // должно быть число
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
        file << "  points: test.csv\n";
        file << "output_files:\n";
        file << "  graph: out.bin\n";
        file << "  identification_api: out_api.bin\n";
    }

    ASSERT_TRUE(fs::exists(temp_config));

    ConfigParser parser(temp_config);
    EXPECT_THROW(parser.parse(), YamlParseError);

    fs::remove(temp_config);
}

// Тест неверного значения (вне диапазона)
TEST_F(ConfigParserTest, InvalidValue) {
    std::string temp_config = "tests/data/temp_invalid_value.yaml";
    {
        std::ofstream file(temp_config);
        file << "pipeline:\n";
        file << "  n_dimensions: 0\n";  // должно быть >= 1
        file << "step1:\n";
        file << "  clustering:\n";
        file << "    method: dbscan\n";
        file << "    eps: -0.1\n";  // должно быть > 0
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
        file << "  points: test.csv\n";
        file << "output_files:\n";
        file << "  graph: out.bin\n";
        file << "  identification_api: out_api.bin\n";
    }

    ASSERT_TRUE(fs::exists(temp_config));

    ConfigParser parser(temp_config);
    EXPECT_THROW(parser.parse(), std::invalid_argument);

    fs::remove(temp_config);
}

// Тест неверного метода кластеризации
TEST_F(ConfigParserTest, InvalidClusteringMethod) {
    std::string temp_config = "tests/data/temp_invalid_method.yaml";
    {
        std::ofstream file(temp_config);
        file << "pipeline:\n";
        file << "  n_dimensions: 3\n";
        file << "step1:\n";
        file << "  clustering:\n";
        file << "    method: unknown\n";  // неверный метод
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
        file << "  points: test.csv\n";
        file << "output_files:\n";
        file << "  graph: out.bin\n";
        file << "  identification_api: out_api.bin\n";
    }

    ASSERT_TRUE(fs::exists(temp_config));

    ConfigParser parser(temp_config);
    EXPECT_THROW(parser.parse(), std::invalid_argument);

    fs::remove(temp_config);
}

// Тест преобразования строк в enum
TEST_F(ConfigParserTest, StringToEnumConversion) {
    ConfigParser parser("tests/data/valid_config.yaml");  // dummy

    EXPECT_EQ(parser.string_to_error_policy("strict"), ErrorHandlingPolicy::STRICT);
    EXPECT_EQ(parser.string_to_error_policy("tolerant"), ErrorHandlingPolicy::TOLERANT);
    EXPECT_EQ(parser.string_to_error_policy("skip_invalid"), ErrorHandlingPolicy::SKIP_INVALID);

    EXPECT_THROW(parser.string_to_error_policy("invalid"), std::invalid_argument);

    EXPECT_EQ(parser.string_to_log_level("debug"), LogLevel::DEBUG);
    EXPECT_EQ(parser.string_to_log_level("info"), LogLevel::INFO);
    EXPECT_EQ(parser.string_to_log_level("warn"), LogLevel::WARN);
    EXPECT_EQ(parser.string_to_log_level("warning"), LogLevel::WARN);
    EXPECT_EQ(parser.string_to_log_level("error"), LogLevel::ERROR);

    EXPECT_THROW(parser.string_to_log_level("invalid"), std::invalid_argument);
}

// Тест парсинга списка строк
TEST_F(ConfigParserTest, ParseStringList) {
    YAML::Node node;
    node.push_back("POLY_RBF");
    node.push_back("BSPLINE");
    node.push_back("HIGH_DEG_POLY");

    ConfigParser parser("tests/data/valid_config.yaml");  // dummy
    auto result = parser.parse_string_list(node);

    ASSERT_EQ(result.size(), 3u);
    EXPECT_EQ(result[0], "POLY_RBF");
    EXPECT_EQ(result[1], "BSPLINE");
    EXPECT_EQ(result[2], "HIGH_DEG_POLY");
}
