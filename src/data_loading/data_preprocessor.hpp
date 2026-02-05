#pragma once

#include <string>
#include <vector>
#include <optional>
#include <Eigen/Dense>
#include "types.hpp"
#include "data_validator.hpp"
#include "outlier_remover.hpp"

namespace data_loading {

/**
 * @brief Конфигурация предобработки данных (объединяет валидацию и удаление выбросов)
 */
struct DataPreprocessorConfig {
    // Валидация
    bool enable_validation = true;
    DataValidatorConfig validator_config;
    
    // Удаление выбросов
    bool enable_outlier_removal = true;
    OutlierRemoverConfig outlier_config;
    
    // Общие
    bool strict_mode = false;  // Если true, ошибки валидации фатальны
    bool verbose = false;
};

/**
 * @brief Результат предобработки данных
 */
struct PreprocessingResult {
    // Отфильтрованные данные
    Eigen::MatrixXd points;
    Eigen::MatrixXd normals;
    std::vector<int> valid_indices;  // Индексы оставшихся точек
    std::vector<int> removed_indices; // Индексы удалённых точек
    
    // Информация о валидации
    std::vector<DataValidator::ValidationIssue> validation_issues;
    bool validation_passed = false;
    
    // Информация об удалении выбросов
    size_t outlier_removed_count = 0;
    OutlierRemovalResult::Statistics outlier_statistics;
    
    // Статистика
    struct Statistics {
        size_t input_point_count = 0;
        size_t output_point_count = 0;
        size_t removed_by_validation = 0;
        size_t removed_by_outliers = 0;
        double validation_time_ms = 0.0;
        double outlier_removal_time_ms = 0.0;
        double total_time_ms = 0.0;
        double outlier_ratio = 0.0;
    } statistics;
    
    bool success = true;
    std::string error_message;
};

/**
 * @brief Класс предобработки данных (Подшаг 1.1)
 * 
 * Объединяет функциональность валидации и удаления выбросов.
 * Согласно математической модели (Paper 1), данные должны удовлетворять
 * свойствам 1-2 модели (разбиение пространства на области Ωᵢ).
 */
class DataPreprocessor {
public:
    explicit DataPreprocessor(const DataPreprocessorConfig& config = {});
    
    /**
     * @brief Выполнить предобработку данных
     * @param points Входные контрольные точки
     * @param normals Входные нормали
     * @return Результат предобработки
     */
    PreprocessingResult process(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Выполнить предобработку с использованием PointCloud/NormalCloud
     * @param points Облако точек
     * @param normals Облако нормалей (опционально)
     * @return Результат предобработки
     */
    PreprocessingResult process(
        const PointCloud& points,
        const std::optional<NormalCloud>& normals = std::nullopt
    );
    
    /**
     * @brief Получить текущую конфигурацию
     */
    const DataPreprocessorConfig& get_config() const { return config_; }
    
    /**
     * @brief Получить список доступных методов удаления выбросов
     */
    static std::vector<std::string> get_outlier_method_names();

private:
    DataPreprocessorConfig config_;
    
    /**
     * @brief Выполнить валидацию данных
     */
    std::vector<DataValidator::ValidationIssue> validate(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Выполнить удаление выбросов
     */
    OutlierRemovalResult remove_outliers(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
    /**
     * @brief Объединить результаты
     */
    void combine_results(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals,
        const std::vector<DataValidator::ValidationIssue>& validation_issues,
        const OutlierRemovalResult& outlier_result,
        PreprocessingResult& result
    ) const;
};

} // namespace data_loading
