#pragma once

#include <vector>
#include <string>
#include <optional>
#include "types.hpp"

/**
 * @brief Конфигурация валидатора данных
 */
struct DataValidatorConfig {
    bool enable_nan_check = true;          ///< Проверка NaN/Inf
    bool enable_normal_check = true;       ///< Проверка нормалей
    bool enable_orthogonality_check = true; ///< Проверка ортогональности (выборочная)
    bool enable_bounding_box_check = true; ///< Проверка bounding box
    bool enable_parallel = true;           ///< OpenMP параллелизм
    double orthogonality_sample_rate = 0.1; ///< Процент точек для проверки ортогональности
    double nan_tolerance = 1e-10;          ///< Допуск для проверки NaN
    double normal_tolerance = 1e-6;        ///< Допуск для проверки нормалей
    double orthogonality_tolerance = 1e-2;  ///< Допуск для проверки ортогональности
    Eigen::VectorXd bounding_box_min;      ///< Минимум bounding box
    Eigen::VectorXd bounding_box_max;      ///< Максимум bounding box
};

/**
 * @brief Валидатор входных данных (Подшаг 1.1.1)
 * 
 * Выполняет валидацию контрольных точек и нормалей перед основной обработкой.
 * Согласно математической модели (Paper 1), данные должны удовлетворять
 * свойствам 1-2 модели (разбиение пространства на области Ωᵢ).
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
        int point_index;      ///< Индекс точки (-1 если не применимо)
        std::string category; ///< Категория: "dimension", "nan", "normal", "orthogonality", "bounding_box"
    };

public:
    /**
     * @brief Статическая полная валидация всех данных (обратная совместимость)
     */
    static std::vector<ValidationIssue> validate_all(
        const PipelineConfig& config,
        const PointCloud& points,
        const std::optional<NormalCloud>& normals,
        const std::vector<ToleranceZone>& tolerance_zones
    );

    /**
     * @brief Полная валидация с конфигурацией
     */
    static std::vector<ValidationIssue> validate_all(
        const PipelineConfig& config,
        const PointCloud& points,
        const std::optional<NormalCloud>& normals,
        const std::vector<ToleranceZone>& tolerance_zones,
        const DataValidatorConfig& validator_config
    );

public:
    // Публичные методы валидации (для тестов) - статические для обратной совместимости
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
    
    /**
     * @brief Проверка ортогональности нормалей к касательной плоскости
     * 
     * Согласно Paper 1 (раздел 2, требование 4), нормали должны быть
     * ортогональны касательной плоскости поверхности.
     * Для выборочной проверки используется метод главных компонент (PCA).
     */
    static std::vector<ValidationIssue> validate_orthogonality(
        const PointCloud& points,
        const NormalCloud& normals,
        double sample_rate = 0.1,
        const DataValidatorConfig& config = {}
    );
    
    /**
     * @brief Проверка точек в bounding box
     */
    static std::vector<ValidationIssue> validate_bounding_box(
        const PointCloud& points,
        const Eigen::VectorXd& min_bound,
        const Eigen::VectorXd& max_bound,
        const DataValidatorConfig& config = {}
    );
    
    /**
     * @brief Проверка согласованности ориентации нормалей
     */
    static std::vector<ValidationIssue> validate_normal_consistency(
        const PointCloud& points,
        const NormalCloud& normals,
        const DataValidatorConfig& config = {}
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
    
    /**
     * @brief Вычисление bounding box для облака точек
     */
    static void compute_bounding_box(
        const PointCloud& points,
        Eigen::VectorXd& min_bound,
        Eigen::VectorXd& max_bound
    );
};
