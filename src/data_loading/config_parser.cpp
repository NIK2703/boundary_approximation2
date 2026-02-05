#include "data_loading/config_parser.hpp"
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <filesystem>

ConfigParser::ConfigParser(const std::string& config_path)
    : config_path_(config_path) {
    if (!std::filesystem::exists(config_path)) {
        throw FileNotFoundError(config_path);
    }
    try {
        // Читаем весь файл в строку для возможного логирования
        std::ifstream file(config_path);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open file: " + config_path);
        }
        std::stringstream ss;
        ss << file.rdbuf();
        std::string content = ss.str();
        file.close();

        // Парсим из строки
        try {
            root_node_ = YAML::Load(content);
        } catch (const YAML::Exception& e) {
            Logger& logger = Logger::instance();
            logger.error("YAML parse error in '" + config_path + "': " + e.what());
            logger.error("File content (first 1000 chars):\n" + content.substr(0, 1000));
            throw YamlParseError("Failed to parse YAML file '" + config_path + "': " + e.what());
        }
    } catch (const std::exception& e) {
        // Перебрасываем дальше
        throw;
    }
}

ConfigParser::ConfigParser(const YAML::Node& root_node)
    : root_node_(root_node) {
}

PipelineConfig ConfigParser::parse() const {
    Logger& logger = Logger::instance();
    logger.debug("Parsing configuration from: " + config_path_);

    try {
        logger.debug("Creating config structure...");
        PipelineConfig config = create_config();

        logger.debug("Validating config...");
        validate_config(config);

        logger.info("Configuration parsed successfully");
        return config;
    } catch (const YAML::Exception& e) {
        throw YamlParseError("Failed to parse YAML: " + std::string(e.what()));
    }
}

PipelineConfig ConfigParser::create_config() const {
    PipelineConfig config;

    // Проверка корневого узла
    if (!root_node_) {
        throw YamlParseError("Empty YAML document");
    }

    // Парсинг всех секций
    parse_pipeline_section(config);
    parse_step1_section(config);
    parse_step2_section(config);
    parse_step3_section(config);
    parse_step4_section(config);
    parse_k_blurred_section(config);
    parse_input_files_section(config);
    parse_output_files_section(config);

    return config;
}

void ConfigParser::parse_pipeline_section(PipelineConfig& config) const {
    Logger& logger = Logger::instance();
    logger.debug("Parsing pipeline section...");
    const auto& pipeline = root_node_["pipeline"];
    if (!pipeline) {
        throw YamlParseError("Missing required section: pipeline");
    }

    config.n_dimensions = get_int(pipeline, "n_dimensions", 3);
    config.random_seed = get_int(pipeline, "random_seed", 42);
    config.checkpoint_dir = get_string(pipeline, "checkpoint_dir", "./checkpoints");
    config.resume = get_bool(pipeline, "resume", false);

    std::string error_policy_str = get_string(pipeline, "error_policy", "tolerant");
    config.error_policy = string_to_error_policy(error_policy_str);

    std::string log_level_str = get_string(pipeline, "log_level", "info");
    config.log_level = string_to_log_level(log_level_str);

    logger.debug("Pipeline config: n_dimensions=" + std::to_string(config.n_dimensions) +
                 ", error_policy=" + error_policy_str +
                 ", log_level=" + log_level_str);

    // Валидация
    if (config.n_dimensions < 1 || config.n_dimensions > 20) {
        throw std::invalid_argument("n_dimensions must be in [1, 20], got: " +
                                    std::to_string(config.n_dimensions));
    }
}

void ConfigParser::parse_step1_section(PipelineConfig& config) const {
    Logger& logger = Logger::instance();
    logger.debug("Parsing step1 section...");
    const auto& step1 = root_node_["step1"];
    if (!step1) {
        throw YamlParseError("Missing required section: step1");
    }

    const auto& clustering = step1["clustering"];
    if (!clustering) {
        throw YamlParseError("Missing step1.clustering");
    }

    config.step1.clustering_method = get_string(clustering, "method", "dbscan");
    config.step1.dbscan_eps = get_float(clustering, "eps", 0.5f);
    config.step1.dbscan_min_samples = get_int(clustering, "min_samples", 5);
    config.step1.kmeans_k = get_int(clustering, "k", 5);
    config.step1.meanshift_bandwidth = get_float(clustering, "bandwidth", 1.0f);

    const auto& axes = step1["axes"];
    if (!axes) {
        throw YamlParseError("Missing step1.axes");
    }

    config.step1.axes_method = get_string(axes, "method", "conditional_variance");
    config.step1.axes_bins = get_int(axes, "bins", 10);
    config.step1.axes_validation = get_bool(axes, "validation", true);
    config.step1.axes_validation_tolerance = get_float(axes, "validation_tolerance", 1e-6f);

    logger.debug("Step1: clustering_method=" + config.step1.clustering_method +
                 ", dbscan_eps=" + std::to_string(config.step1.dbscan_eps) +
                 ", axes_method=" + config.step1.axes_method +
                 ", axes_bins=" + std::to_string(config.step1.axes_bins));

    // Валидация
    const std::vector<std::string> valid_methods = {"dbscan", "kmeans", "meanshift"};
    if (std::find(valid_methods.begin(), valid_methods.end(),
                  config.step1.clustering_method) == valid_methods.end()) {
        throw std::invalid_argument("Invalid clustering method: " + config.step1.clustering_method);
    }

    const std::vector<std::string> valid_axes_methods = {"variance", "conditional_variance"};
    if (std::find(valid_axes_methods.begin(), valid_axes_methods.end(),
                  config.step1.axes_method) == valid_axes_methods.end()) {
        throw std::invalid_argument("Invalid axes method: " + config.step1.axes_method);
    }

    if (config.step1.dbscan_eps <= 0) {
        throw std::invalid_argument("dbscan_eps must be positive");
    }
    if (config.step1.dbscan_min_samples < 1) {
        throw std::invalid_argument("dbscan_min_samples must be >= 1");
    }
    if (config.step1.kmeans_k < 1) {
        throw std::invalid_argument("kmeans_k must be >= 1");
    }
    if (config.step1.meanshift_bandwidth <= 0) {
        throw std::invalid_argument("meanshift_bandwidth must be positive");
    }
    if (config.step1.axes_bins < 1) {
        throw std::invalid_argument("axes_bins must be >= 1");
    }
}

void ConfigParser::parse_step2_section(PipelineConfig& config) const {
    Logger& logger = Logger::instance();
    logger.debug("Parsing step2 section...");
    const auto& step2 = root_node_["step2"];
    if (!step2) {
        throw YamlParseError("Missing required section: step2");
    }

    config.step2.lambda = get_float(step2, "lambda", 1.0f);
    config.step2.mu = get_float(step2, "mu", 1.0f);
    config.step2.max_attempts = get_int(step2, "max_attempts", 5);
    config.step2.auto_select_type = get_bool(step2, "auto_select_type", true);
    config.step2.max_degree = get_int(step2, "max_degree", 5);
    config.step2.max_rbf_centers = get_int(step2, "max_rbf_centers", 50);
    config.step2.tolerance = get_float(step2, "tolerance", 1e-3f);

    if (step2["approximation_types"]) {
        config.step2.approximation_types = parse_string_list(step2["approximation_types"]);
    }

    logger.debug("Step2: lambda=" + std::to_string(config.step2.lambda) +
                 ", mu=" + std::to_string(config.step2.mu) +
                 ", max_degree=" + std::to_string(config.step2.max_degree) +
                 ", tolerance=" + std::to_string(config.step2.tolerance));

    // Валидация
    if (config.step2.lambda < 0) {
        throw std::invalid_argument("lambda must be >= 0");
    }
    if (config.step2.mu < 0) {
        throw std::invalid_argument("mu must be >= 0");
    }
    if (config.step2.max_attempts < 1) {
        throw std::invalid_argument("max_attempts must be >= 1");
    }
    if (config.step2.max_degree < 1) {
        throw std::invalid_argument("max_degree must be >= 1");
    }
    if (config.step2.max_rbf_centers < 1) {
        throw std::invalid_argument("max_rbf_centers must be >= 1");
    }
    if (config.step2.tolerance <= 0) {
        throw std::invalid_argument("tolerance must be positive");
    }
}

void ConfigParser::parse_step3_section(PipelineConfig& config) const {
    Logger& logger = Logger::instance();
    logger.debug("Parsing step3 section...");
    const auto& step3 = root_node_["step3"];
    if (!step3) {
        throw YamlParseError("Missing required section: step3");
    }

    config.step3.remove_parallel = get_bool(step3, "remove_parallel", true);
    config.step3.merge_similar = get_bool(step3, "merge_similar", true);
    config.step3.similarity_tolerance = get_float(step3, "similarity_tolerance", 1e-4f);
    config.step3.remove_sparse = get_bool(step3, "remove_sparse", true);
    config.step3.min_points = get_int(step3, "min_points", 3);
    config.step3.check_consistency = get_bool(step3, "check_consistency", true);
    config.step3.consistency_tolerance = get_float(step3, "consistency_tolerance", 1e-3f);

    logger.debug("Step3: min_points=" + std::to_string(config.step3.min_points) +
                 ", remove_parallel=" + std::string(config.step3.remove_parallel ? "true" : "false") +
                 ", merge_similar=" + std::string(config.step3.merge_similar ? "true" : "false") +
                 ", remove_sparse=" + std::string(config.step3.remove_sparse ? "true" : "false"));

    // Валидация
    if (config.step3.min_points < 1) {
        throw std::invalid_argument("min_points must be >= 1");
    }
    if (config.step3.similarity_tolerance <= 0) {
        throw std::invalid_argument("similarity_tolerance must be positive");
    }
    if (config.step3.consistency_tolerance <= 0) {
        throw std::invalid_argument("consistency_tolerance must be positive");
    }
}

void ConfigParser::parse_step4_section(PipelineConfig& config) const {
    Logger& logger = Logger::instance();
    logger.debug("Parsing step4 section...");
    const auto& step4 = root_node_["step4"];
    if (!step4) {
        throw YamlParseError("Missing required section: step4");
    }

    config.step4.strict_mode = get_bool(step4, "strict_mode", false);
    config.step4.boundary_tolerance = get_float(step4, "boundary_tolerance", 1e-6f);
    config.step4.k_blurred = get_float(step4, "k_blurred", 0.1f);

    logger.debug("Step4: strict_mode=" + std::string(config.step4.strict_mode ? "true" : "false") +
                 ", boundary_tolerance=" + std::to_string(config.step4.boundary_tolerance) +
                 ", k_blurred=" + std::to_string(config.step4.k_blurred));

    // Валидация
    if (config.step4.boundary_tolerance <= 0) {
        throw std::invalid_argument("boundary_tolerance must be positive");
    }
    if (config.step4.k_blurred <= 0) {
        throw std::invalid_argument("k_blurred must be positive");
    }
}

void ConfigParser::parse_k_blurred_section(PipelineConfig& config) const {
    const auto& k_blurred = root_node_["k_blurred_check"];
    if (!k_blurred) {
        // Это секция опциональная, используем значения по умолчанию
        return;
    }

    config.k_blurred_check.enabled = get_bool(k_blurred, "enabled", true);
    config.k_blurred_check.k_value = get_float(k_blurred, "k_value", 0.1f);
    config.k_blurred_check.quick_identification = get_bool(k_blurred, "quick_identification", true);
    config.k_blurred_check.fail_action = get_string(k_blurred, "fail_action", "warn");

    // Валидация
    if (config.k_blurred_check.k_value <= 0) {
        throw std::invalid_argument("k_blurred_check.k_value must be positive");
    }

    const std::vector<std::string> valid_actions = {"warn", "error", "ignore"};
    if (std::find(valid_actions.begin(), valid_actions.end(),
                  config.k_blurred_check.fail_action) == valid_actions.end()) {
        throw std::invalid_argument("Invalid fail_action: " + config.k_blurred_check.fail_action);
    }
}

void ConfigParser::parse_input_files_section(PipelineConfig& config) const {
    Logger& logger = Logger::instance();
    logger.debug("Parsing input_files section...");
    const auto& input_files = root_node_["input_files"];
    if (!input_files) {
        throw YamlParseError("Missing required section: input_files");
    }

    config.input_files.points = get_string(input_files, "points", "");
    config.input_files.normals = get_string(input_files, "normals", "");
    config.input_files.tolerance_zones = get_string(input_files, "tolerance_zones", "");
    config.input_files.metadata = get_string(input_files, "metadata", "");

    logger.debug("Input files: points=" + config.input_files.points +
                 ", normals=" + config.input_files.normals +
                 ", tolerance_zones=" + config.input_files.tolerance_zones +
                 ", metadata=" + config.input_files.metadata);

    // Обязательное поле
    if (config.input_files.points.empty()) {
        throw YamlParseError("Missing required field: input_files.points");
    }
}

void ConfigParser::parse_output_files_section(PipelineConfig& config) const {
    Logger& logger = Logger::instance();
    logger.debug("Parsing output_files section...");
    const auto& output_files = root_node_["output_files"];
    if (!output_files) {
        throw YamlParseError("Missing required section: output_files");
    }

    config.output_files.graph = get_string(output_files, "graph", "output/final_graph.bin");
    config.output_files.identification_api = get_string(output_files, "identification_api", "output/identification_api.bin");
    config.output_files.report = get_string(output_files, "report", "output/report.txt");
    config.output_files.statistics = get_string(output_files, "statistics", "output/stats.csv");

    logger.debug("Output files: graph=" + config.output_files.graph +
                 ", identification_api=" + config.output_files.identification_api);

    // Обязательные поля
    if (config.output_files.graph.empty()) {
        throw YamlParseError("Missing required field: output_files.graph");
    }
    if (config.output_files.identification_api.empty()) {
        throw YamlParseError("Missing required field: output_files.identification_api");
    }
}

ErrorHandlingPolicy ConfigParser::string_to_error_policy(const std::string& s) const {
    std::string lower = s;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

    if (lower == "strict") return ErrorHandlingPolicy::STRICT;
    if (lower == "tolerant") return ErrorHandlingPolicy::TOLERANT;
    if (lower == "skip_invalid") return ErrorHandlingPolicy::SKIP_INVALID;

    throw std::invalid_argument("Invalid error_policy: " + s);
}

LogLevel ConfigParser::string_to_log_level(const std::string& s) const {
    std::string lower = s;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

    if (lower == "debug") return LogLevel::DEBUG;
    if (lower == "info") return LogLevel::INFO;
    if (lower == "warn" || lower == "warning") return LogLevel::WARN;
    if (lower == "error") return LogLevel::ERROR;

    throw std::invalid_argument("Invalid log_level: " + s);
}

std::vector<std::string> ConfigParser::parse_string_list(const YAML::Node& node) const {
    std::vector<std::string> result;
    for (const auto& item : node) {
        result.push_back(item.as<std::string>());
    }
    return result;
}

void ConfigParser::validate_config(const PipelineConfig& config) const {
    Logger& logger = Logger::instance();
    std::vector<std::string> errors;

    // Проверка n_dimensions
    if (config.n_dimensions < 1 || config.n_dimensions > 20) {
        errors.push_back("n_dimensions must be in [1, 20]");
    }

    // Проверка путей к файлам
    if (config.input_files.points.empty()) {
        errors.push_back("input_files.points is required");
    }

    if (errors.empty()) {
        logger.debug("Configuration validation passed");
    } else {
        std::string msg = "Configuration validation failed:\n";
        for (const auto& err : errors) {
            msg += "  - " + err + "\n";
        }
        throw std::invalid_argument(msg);
    }
}

// Вспомогательные геттеры
bool ConfigParser::get_bool(const YAML::Node& node, const std::string& key, bool default_val) const {
    if (node[key]) {
        return node[key].as<bool>();
    }
    return default_val;
}

int ConfigParser::get_int(const YAML::Node& node, const std::string& key, int default_val) const {
    if (node[key]) {
        return node[key].as<int>();
    }
    return default_val;
}

float ConfigParser::get_float(const YAML::Node& node, const std::string& key, float default_val) const {
    if (node[key]) {
        return node[key].as<float>();
    }
    return default_val;
}

std::string ConfigParser::get_string(const YAML::Node& node, const std::string& key, const std::string& default_val) const {
    if (node[key]) {
        return node[key].as<std::string>();
    }
    return default_val;
}
