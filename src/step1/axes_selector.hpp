#pragma once

#include <vector>
#include <Eigen/Dense>
#include "../../src/data_loading/types.hpp"
#include "boundary_graph.hpp"

/**
 * @brief Модуль выбора осей проекций для Шага 1
 * 
 * Отвечает за выбор порядка осей l₁, l₂, ..., lₙ, по которым будут
 * последовательно выполняться проекции и кластеризация.
 */

namespace step1 {

/**
 * @brief Результат выбора осей
 */
struct AxesSelectionResult {
    std::vector<int> axes;           // порядок осей [l₁, l₂, ..., lₙ]
    std::vector<double> variances;   // дисперсии по выбранным осям
};

/**
 * @brief Класс для выбора осей проекций
 */
class AxesSelector {
public:
    /**
     * @brief Конструктор
     * @param n_dimensions размерность пространства
     * @param method метод выбора: "variance" или "conditional_variance"
     * @param bins количество бинов для условной вариации
     */
    AxesSelector(int n_dimensions, const std::string& method = "variance", int bins = 10);
    
    /**
     * @brief Выбор осей проекций на основе облака точек
     * @param points матрица точек (m × n)
     * @return результат выбора
     */
    AxesSelectionResult select_axes(const Eigen::MatrixXd& points) const;

    /**
     * @brief Простой выбор по общей дисперсии (метод 1.2.1)
     */
    AxesSelectionResult select_by_variance(const Eigen::MatrixXd& points) const;

    /**
     * @brief Выбор по условной вариации (метод 1.2.2)
     */
    AxesSelectionResult select_by_conditional_variance(const Eigen::MatrixXd& points) const;

    /**
     * @brief Валидация выбранных осей (проверка Свойства 3)
     * 
     * Проверяет, что выбранные оси обеспечивают однозначность пересечений.
     * Упрощённая проверка: для каждой границы (узла уровня 1) проверяет,
     * что проекции на оставшиеся оси уникальны.
     * 
     * @param graph построенный граф (уровень 1 уже построен)
     * @param tolerance допуск для сравнения
     * @return true если валидация пройдена
     */
    bool validate_axes(const BoundaryGraph& graph, double tolerance = 1e-6) const;

private:
    int n_dimensions_;
    std::string method_;
    int bins_;

    /**
     * @brief Вычисление дисперсии по каждой оси
     */
    std::vector<double> compute_variances(const Eigen::MatrixXd& points) const;

    /**
     * @brief Проекция точки на все оси, кроме исключаемой
     */
    Eigen::VectorXd project_excluding_axis(const Eigen::VectorXd& point, int exclude_axis) const;
};

} // namespace step1
