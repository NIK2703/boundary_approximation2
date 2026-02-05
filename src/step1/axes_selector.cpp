#include "step1/axes_selector.hpp"
#include <algorithm>
#include <numeric>
#include <iostream>
#include <omp.h>

namespace step1 {

AxesSelector::AxesSelector(int n_dimensions, const std::string& method, int bins)
    : n_dimensions_(n_dimensions)
    , method_(method)
    , bins_(bins) {
    if (n_dimensions <= 0) {
        throw std::invalid_argument("AxesSelector: n_dimensions must be positive");
    }
}

AxesSelectionResult AxesSelector::select_axes(const Eigen::MatrixXd& points) const {
    if (method_ == "variance") {
        return select_by_variance(points);
    } else if (method_ == "conditional_variance") {
        return select_by_conditional_variance(points);
    } else {
        throw std::invalid_argument("Unknown axes selection method: " + method_);
    }
}

AxesSelectionResult AxesSelector::select_by_variance(const Eigen::MatrixXd& points) const {
    const int m = points.rows();
    const int n = points.cols();

    if (n != n_dimensions_) {
        throw std::invalid_argument("Points dimension mismatch: expected " + 
                                    std::to_string(n_dimensions_) + ", got " + std::to_string(n));
    }

    // Вычисление дисперсий по каждой оси
    auto variances = compute_variances(points);

    // Создание пар (дисперсия, индекс_оси) и сортировка по убыванию дисперсии
    std::vector<std::pair<double, int>> var_idx;
    var_idx.reserve(n);
    for (int i = 0; i < n; ++i) {
        var_idx.emplace_back(variances[i], i);
    }
    std::sort(var_idx.begin(), var_idx.end(), 
              [](const auto& a, const auto& b) { return a.first > b.first; });

    // Извлечение отсортированных индексов осей
    AxesSelectionResult result;
    result.axes.reserve(n);
    result.variances.reserve(n);
    for (const auto& [var, idx] : var_idx) {
        result.axes.push_back(idx);
        result.variances.push_back(var);
    }

    return result;
}

std::vector<double> AxesSelector::compute_variances(const Eigen::MatrixXd& points) const {
    const int m = points.rows();
    const int n = points.cols();

    std::vector<double> variances(n, 0.0);
    std::vector<double> means(n, 0.0);

    // Вычисление средних (параллельно)
    #pragma omp parallel for
    for (int d = 0; d < n; ++d) {
        double sum = 0.0;
        for (int i = 0; i < m; ++i) {
            sum += points(i, d);
        }
        means[d] = sum / m;
    }

    // Вычисление дисперсий (параллельно)
    #pragma omp parallel for
    for (int d = 0; d < n; ++d) {
        double var_sum = 0.0;
        for (int i = 0; i < m; ++i) {
            double diff = points(i, d) - means[d];
            var_sum += diff * diff;
        }
        variances[d] = var_sum / (m - 1);  // несмещённая оценка
    }

    return variances;
}

Eigen::VectorXd AxesSelector::project_excluding_axis(const Eigen::VectorXd& point, int exclude_axis) const {
    const int n = point.size();
    Eigen::VectorXd proj(n - 1);
    int proj_idx = 0;
    for (int d = 0; d < n; ++d) {
        if (d == exclude_axis) continue;
        proj[proj_idx++] = point[d];
    }
    return proj;
}

AxesSelectionResult AxesSelector::select_by_conditional_variance(const Eigen::MatrixXd& points) const {
    const int m = points.rows();
    const int n = points.cols();

    if (n != n_dimensions_) {
        throw std::invalid_argument("Points dimension mismatch");
    }

    std::vector<double> conditional_vars(n, 0.0);

    // Для каждой оси (параллельный внешний цикл)
    #pragma omp parallel for
    for (int target_axis = 0; target_axis < n; ++target_axis) {
        // Группировка по остальным осям через бинизацию
        // Ключ группировки: битовое представление номеров бинов для каждой из (n-1) осей
        // Для простоты используем std::unordered_map с вектором как ключом
        
        std::unordered_map<std::string, std::vector<double>> groups;
        // Ключ: строка, кодирующая бины по всем осям кроме target_axis
        
        for (int i = 0; i < m; ++i) {
            // Определяем бины для всех осей кроме target_axis
            std::string key;
            for (int d = 0; d < n; ++d) {
                if (d == target_axis) continue;
                // Находим диапазон по оси d
                double min_val = points.col(d).minCoeff();
                double max_val = points.col(d).maxCoeff();
                int bin = 0;
                if (max_val > min_val) {
                    bin = static_cast<int>(bins_ * (points(i, d) - min_val) / (max_val - min_val));
                    if (bin >= bins_) bin = bins_ - 1;
                }
                key += std::to_string(d) + ":" + std::to_string(bin) + ";";
            }
            groups[key].push_back(points(i, target_axis));
        }

        // Вычисляем среднюю дисперсию по группам
        double total_var = 0.0;
        int valid_groups = 0;
        for (const auto& [key, values] : groups) {
            if (values.size() < 2) continue;
            double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
            double var_sum = 0.0;
            for (double v : values) {
                double diff = v - mean;
                var_sum += diff * diff;
            }
            total_var += var_sum / (values.size() - 1);
            valid_groups++;
        }

        conditional_vars[target_axis] = (valid_groups > 0) ? total_var / valid_groups : 0.0;
    }

    // Сортировка по возрастанию условной дисперсии (меньше = лучше)
    std::vector<std::pair<double, int>> var_idx;
    var_idx.reserve(n);
    for (int i = 0; i < n; ++i) {
        var_idx.emplace_back(conditional_vars[i], i);
    }
    std::sort(var_idx.begin(), var_idx.end());

    AxesSelectionResult result;
    result.axes.reserve(n);
    result.variances.reserve(n);
    for (const auto& [var, idx] : var_idx) {
        result.axes.push_back(idx);
        result.variances.push_back(var);
    }

    return result;
}

bool AxesSelector::validate_axes(const BoundaryGraph& graph, double tolerance) const {
    // Валидация осей проекций
    // Проверяем, что projection_axes - это корректная перестановка 0..n-1
    
    if (graph.projection_axes.empty()) {
        return false;
    }
    
    const int n = graph.n_dimensions;
    
    // Проверка: корректность перестановки осей
    if (static_cast<int>(graph.projection_axes.size()) != n) {
        return false;
    }
    std::vector<bool> used(n, false);
    for (int axis : graph.projection_axes) {
        if (axis < 0 || axis >= n) {
            return false;
        }
        if (used[axis]) {
            return false;  // дублирование оси
        }
        used[axis] = true;
    }
    
    return true;
}

} // namespace step1
