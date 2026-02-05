#pragma once

#include <string>
#include <vector>
#include <optional>
#include "types.hpp"
#include "config_parser.hpp"
#include "csv_parser.hpp"
#include "json_parser.hpp"
#include "data_validator.hpp"
#include "../utils/logger.hpp"
#include "../utils/timer.hpp"

/**
 * @brief Основной загрузчик входных данных для пайплайна
 *
 * Отвечает за:
 * - Загрузку конфигурационного YAML файла
 * - Загрузку контрольных точек из CSV
 * - Загрузку нормалей (опционально)
 * - Загрузку зон погрешности (опционально)
 * - Загрузку метаданных (опционально)
 * - Валидацию всех данных
 * - Обработку ошибок согласно политике
 */
class InputDataLoader {
public:
    /**
     * @brief Конструктор
     * @param config_path Путь к конфигурационному YAML файлу
     * @param error_policy Политика обработки ошибок
     * @param log_level Уровень логирования
     */
    explicit InputDataLoader(
        const std::string& config_path,
        ErrorHandlingPolicy error_policy = ErrorHandlingPolicy::TOLERANT,
        LogLevel log_level = LogLevel::INFO
    );

    /**
     * @brief Загрузка и валидация всех данных
     * @return Загруженные и проверенные данные
     * @throws DataLoaderException При ошибках загрузки
     * @throws DataValidationError При ошибках валидации (в STRICT режиме)
     */
    LoadedData load();

    // Геттеры
    const PipelineConfig& config() const { return data_.config; }
    const PointCloud& points() const { return data_.points; }
    const std::optional<NormalCloud>& normals() const { return data_.normals; }
    const std::vector<ToleranceZone>& tolerance_zones() const { return data_.tolerance_zones; }
    const std::optional<Metadata>& metadata() const { return data_.metadata; }
    const LoadingTiming& timing() const { return data_.timing; }

    /**
     * @brief Проверка наличия нормалей
     */
    bool has_normals() const { return data_.normals.has_value(); }

    /**
     * @brief Проверка наличия зон погрешности
     */
    bool has_tolerance_zones() const { return !data_.tolerance_zones.empty(); }

    /**
     * @brief Проверка наличия метаданных
     */
    bool has_metadata() const { return data_.metadata.has_value(); }

    /**
     * @brief Получение всех проблем валидации
     */
    const std::vector<DataValidator::ValidationIssue>& validation_issues() const {
        return validation_issues_;
    }

    /**
     * @brief Проверка, прошли ли данные валидацию (без ошибок)
     */
    bool is_valid() const {
        for (const auto& issue : validation_issues_) {
            if (issue.severity == DataValidator::ValidationResult::ERROR) {
                return false;
            }
        }
        return true;
    }

private:
    std::string config_path_;
    ErrorHandlingPolicy error_policy_;
    LogLevel log_level_;
    LoadedData data_;
    std::vector<DataValidator::ValidationIssue> validation_issues_;
    Timer timer_;

    // Этапы загрузки
    void load_config();
    void load_points();
    void load_normals();
    void load_tolerance_zones();
    void load_metadata();
    void validate();
    void handle_validation_errors();
};
