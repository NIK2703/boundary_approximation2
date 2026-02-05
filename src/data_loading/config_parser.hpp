#pragma once

#include <string>
#include <yaml-cpp/yaml.h>

#include "../utils/logger.hpp"
#include "types.hpp"

/**
 * @brief Парсер конфигурационного YAML файла
 */
class ConfigParser {
public:
    /**
     * @brief Конструктор из файла
     */
    explicit ConfigParser(const std::string& config_path);

    /**
     * @brief Конструктор из уже загруженного YAML::Node
     */
    explicit ConfigParser(const YAML::Node& root_node);

    /**
     * @brief Парсинг конфигурации
     * @return Заполненная структура PipelineConfig
     * @throws std::invalid_argument при ошибках валидации
     * @throws YamlParseError при ошибках парсинга
     */
    PipelineConfig parse() const;

public:
    // Преобразование строк в enum (для тестов и внешнего использования)
    ErrorHandlingPolicy string_to_error_policy(const std::string& s) const;
    LogLevel string_to_log_level(const std::string& s) const;

    // Вспомогательные методы (для тестов)
    std::vector<std::string> parse_string_list(const YAML::Node& node) const;

private:
    std::string config_path_;
    YAML::Node root_node_;

    // Вспомогательные методы парсинга
    PipelineConfig create_config() const;
    void parse_pipeline_section(PipelineConfig& config) const;
    void parse_step1_section(PipelineConfig& config) const;
    void parse_step2_section(PipelineConfig& config) const;
    void parse_step3_section(PipelineConfig& config) const;
    void parse_step4_section(PipelineConfig& config) const;
    void parse_k_blurred_section(PipelineConfig& config) const;
    void parse_input_files_section(PipelineConfig& config) const;
    void parse_output_files_section(PipelineConfig& config) const;

    // Вспомогательные методы
    void validate_config(const PipelineConfig& config) const;
    bool get_bool(const YAML::Node& node, const std::string& key, bool default_val) const;
    int get_int(const YAML::Node& node, const std::string& key, int default_val) const;
    float get_float(const YAML::Node& node, const std::string& key, float default_val) const;
    std::string get_string(const YAML::Node& node, const std::string& key, const std::string& default_val) const;
};
