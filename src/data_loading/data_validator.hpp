#pragma once

#include <vector>
#include <string>
#include "types.hpp"

/**
 * @brief Валидатор входных данных
 */
class DataValidator {
public:
    /**
     * @brief Уровень серьёзности проблемы валидации
     */
    enum class ValidationResult {
        VALID,   ///< Данные корректны
        WARNING, ///< Предупреждение (не фатально)
        ERROR    ///< Ошибка (фатально в STRICT режиме)
    };

    /**
     * @brief Информация о проблеме валидации
     */
    struct ValidationIssue {
        ValidationResult severity;
        std::string message;
        std::string details;
    };

    /**
     * @brief Полная валидация всех данных
     * @return Список всех обнаруженных проблем
     */
    static std::vector<ValidationIssue> validate_all(
        const PipelineConfig& config,
        const PointCloud& points,
        const std::optional<NormalCloud>& normals,
        const std::vector<ToleranceZone>& tolerance_zones
    );

public:
    // Вспомогательные методы валидации (для тестов)
    static std::vector<ValidationIssue> validate_points(
        const PipelineConfig& config,
        const PointCloud& points
    );
    static std::vector<ValidationIssue> validate_normals(
        const PipelineConfig& config,
        const PointCloud& points,
        const NormalCloud& normals
    );
    static std::vector<ValidationIssue> validate_tolerance_zones(
        const PipelineConfig& config,
        const PointCloud& points,
        const std::vector<ToleranceZone>& zones
    );
    static bool is_normalized(const Eigen::VectorXd& v, double tolerance = 1e-6);

private:
    // Вспомогательные методы валидации
    static std::vector<ValidationIssue> validate_config(const PipelineConfig& config);
    static std::vector<ValidationIssue> validate_cross_references(
        const PointCloud& points,
        const std::optional<NormalCloud>& normals
    );

    // Вспомогательные методы
    static bool is_valid_cluster_id(int cluster_id);
};
