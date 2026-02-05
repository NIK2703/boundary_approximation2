# Детализированный подплан: Подшаг 1.1 - Предобработка данных (C++/CUDA)

## 1. Введение и контекст

### 1.1. Цель подшага 1.1

Подшаг 1.1 выполняет предобработку входных контрольных точек перед основным алгоритмом инициализации. Согласно математической модели из статей (Paper 1, Paper 2), данные должны удовлетворять свойствам 1-2 модели (разбиение пространства на области Ωᵢ). Наличие некорректных точек (выбросов, ошибок измерений) нарушает эти свойства и приводит к некорректному построению границ Γᵢⱼ.

### 1.2. Входные данные

- **Контрольные точки**: матрица `P ∈ ℝᵐˣⁿ` (m точек в n-мерном пространстве)
- **Нормали**: матрица `N ∈ ℝᵐˣⁿ` (нормали в каждой контрольной точке)
- **Метаданные**: количество точек m, размерность n

### 1.3. Выходные данные

- **Отфильтрованные точки**: матрица `P' ∈ ℝᵐ'ˣⁿ` (m' ≤ m)
- **Отфильтрованные нормали**: матрица `N' ∈ ℝᵐ'ˣⁿ`
- **Карта индексов**: вектор `valid_indices` (индексы оставшихся точек в исходном массиве)
- **Статистика фильтрации**: количество удалённых точек по категориям

---

## 2. Компонент 1.1.1: Валидация контрольных точек

### 2.1. Описание задачи

Валидация проверяет корректность входных данных перед началом обработки. Согласно Paper 1 (раздел 2), элементы размерности должны быть корректно определены, а элементы lower dimensionality ограничены элементами higher dimensionality.

### 2.2. Категории проверок

#### 2.2.1. Проверка структурной целостности

| Проверка | Описание | Критерий успеха |
|----------|----------|-----------------|
| Размерность матриц | m = P.rows() = N.rows() | m > 0 |
| Согласованность размеров | P.cols() = N.cols() = n | n ≥ 2 |
| Непротиворечивость данных | Все значения ≠ NaN, ≠ Inf | Все finite |

#### 2.2.2. Проверка нормалей

Согласно Paper 1 (раздел 2, требование 4), нормали должны быть ортогональны касательной плоскости поверхности. На практике это означает:

| Проверка | Описание | Критерий успеха |
|----------|----------|-----------------|
| Ненулевая нормаль | `||nᵢ|| > ε` | ε = 1e-10 |
| Единичная нормаль | `| ||nᵢ|| - 1 | < δ` | δ = 1e-6 (опционально) |
| Ортогональность | `(pᵢ - pⱼ) · nᵢ ≈ 0` | Выборочная проверка |

#### 2.2.3. Проверка границ пространства

| Проверка | Описание | Критерий успеха |
|----------|----------|-----------------|
| Точки внутри bounding box | `pᵢ ∈ [min_bound, max_bound]` | Все точки внутри |
| Нормали указывают наружу | Согласованность ориентации | Проверка связности |

### 2.3. Инструменты реализации

#### 2.3.1. CPU-валидация (Eigen)

```cpp
// Инструменты: Eigen, C++ STL
#include <Eigen/Dense>
#include <cmath>
#include <limits>

class DataValidator {
public:
    struct ValidationResult {
        bool is_valid;
        std::vector<std::string> errors;
        std::vector<std::string> warnings;
        size_t invalid_point_count;
    };

    ValidationResult validate(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
};
```

#### 2.3.2. GPU-валидация (CUDA Thrust)

```cpp
// Инструменты: Thrust, CUDA
#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/copy.h>

struct validate_point : thrust::unary_function<int, bool> {
    float epsilon;
    
    __device__ bool operator()(const Point& p) const;
};

struct validate_normal : thrust::unary_function<int, bool> {
    float epsilon;
    
    __device__ bool operator()(const Normal& n) const;
};
```

### 2.4. Детали реализации

#### 2.4.1. CPU-версия (последовательная)

```cpp
ValidationResult DataValidator::validate(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals
) {
    ValidationResult result;
    result.is_valid = true;
    
    // Проверка 1: Размеры матриц
    if (points.rows() == 0) {
        result.errors.push_back("Empty points matrix");
        result.is_valid = false;
    }
    if (points.cols() != normals.cols()) {
        result.errors.push_back("Dimension mismatch: points.cols() != normals.cols()");
        result.is_valid = false;
    }
    
    // Проверка 2: NaN и Inf
    for (int i = 0; i < points.rows(); ++i) {
        for (int j = 0; j < points.cols(); ++j) {
            if (!std::isfinite(points(i, j))) {
                result.errors.push_back("Non-finite value in points at (" + 
                    std::to_string(i) + ", " + std::to_string(j) + ")");
                result.is_valid = false;
            }
        }
    }
    
    // Проверка 3: Ненулевые нормали
    const float epsilon = 1e-10f;
    for (int i = 0; i < normals.rows(); ++i) {
        float norm = normals.row(i).norm();
        if (norm < epsilon) {
            result.errors.push_back("Zero normal at point " + std::to_string(i));
            result.invalid_point_count++;
        }
    }
    
    return result;
}
```

#### 2.4.2. GPU-версия (параллельная)

```cpp
// CUDA ядро для проверки точек
__global__ void validate_points_kernel(
    const float3* points,
    int n_points,
    int* valid_flags,
    float nan_value
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;
    
    const float3 p = points[idx];
    bool valid = (isfinite(p.x) && isfinite(p.y) && isfinite(p.z));
    valid_flags[idx] = valid ? 1 : 0;
}

// CUDA ядро для проверки нормалей
__global__ void validate_normals_kernel(
    const float3* normals,
    int n_normals,
    int* valid_flags,
    float epsilon
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_normals) return;
    
    const float3 n = normals[idx];
    float norm = sqrtf(n.x*n.x + n.y*n.y + n.z*n.z);
    valid_flags[idx] = (norm > epsilon) ? 1 : 0;
}
```

### 2.5. Обоснование выбора инструментов

| Инструмент | Обоснование |
|------------|-------------|
| **Eigen** | Эффективные векторные операции, встроенные проверки NaN/Inf, широкая распространённость |
| **Thrust** | STL-подобный интерфейс для GPU, автоматическая оптимизация, интеграция с CUDA |
| **CUDA kernels** | Максимальный контроль над параллелизмом, возможность использования shared memory |
| **C++ exceptions** | Информативные сообщения об ошибках, возможность graceful degradation |

### 2.6. Критерии приёмки

- [ ] Все корректные точки проходят проверку (true positive rate = 100%)
- [ ] Все некорректные точки обнаруживаются (true negative rate = 100%)
- [ ] Сообщения об ошибках информативны (содержат индекс точки и тип ошибки)
- [ ] Время валидации: O(m × n), линейная сложность
- [ ] Память: O(1) дополнительно (только флаги)

---

## 3. Компонент 1.1.2: Удаление выбросов

### 3.1. Описание задачи

Удаление выбросов (outliers) необходимо для очистки данных от точек, которые не соответствуют предполагаемой модели поверхности. Согласно Paper 1 (раздел 2), элементы lower dimensionality должны быть ограничены элементами higher dimensionality. Выбросы нарушают это свойство.

### 3.2. Методы обнаружения выбросов

#### 3.2.1. Метод межквартильного размаха (IQR)

| Параметр | Описание | Значение по умолчанию |
|----------|----------|----------------------|
| multiplier | Множитель IQR | 1.5 |

**Алгоритм:**
1. Вычислить расстояния всех точек от центроида
2. Отсортировать расстояния
3. Вычислить Q1 (25%) и Q3 (75%)
4. IQR = Q3 - Q1
5. Границы: [Q1 - k×IQR, Q3 + k×IQR]
6. Удалить точки вне границ

#### 3.2.2. Метод Z-score

| Параметр | Описание | Значение по умолчанию |
|----------|----------|----------------------|
| threshold | Порог Z-score | 3.0 |

**Алгоритм:**
1. Вычислить среднее μ и стандартное отклонение σ расстояний
2. Для каждой точки: Z = |d - μ| / σ
3. Удалить точки с Z > threshold

#### 3.2.3. Метод расстояния до k-го соседа (LOF - Local Outlier Factor)

| Параметр | Описание | Значение по умолчанию |
|----------|----------|----------------------|
| k | Количество соседей | 10 |
| threshold | Порог LOF | 2.0 |

**Алгоритм:**
1. Для каждой точки найти k ближайших соседей
2. Вычислить reachability distance
3. Вычислить LOF для каждой точки
4. Удалить точки с LOF > threshold

### 3.3. Инструменты реализации

#### 3.3.1. CPU-реализация (OpenMP)

```cpp
// Инструменты: OpenMP, Eigen, C++ STL
#include <vector>
#include <algorithm>
#include <numeric>
#include <omp.h>

class OutlierRemover {
public:
    struct RemovalResult {
        Eigen::MatrixXd filtered_points;
        Eigen::MatrixXd filtered_normals;
        std::vector<int> valid_indices;
        size_t removed_count;
        double threshold_used;
    };
    
    enum class Method {
        IQR,
        Z_SCORE,
        LOF
    };
    
    struct Config {
        Method method = Method::IQR;
        double multiplier = 1.5;  // Для IQR
        double z_threshold = 3.0;  // Для Z-score
        int k_neighbors = 10;       // Для LOF
        double lof_threshold = 2.0; // Для LOF
    };
    
    RemovalResult remove(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals,
        const Config& config
    );
};
```

#### 3.3.2. GPU-реализация (CUDA)

```cpp
// Инструменты: CUDA, Thrust, cuBLAS
#include <cublas_v2.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>

struct compute_distance_centroid {
    const float3 centroid;
    
    __device__ float operator()(const float3& p) const {
        float dx = p.x - centroid.x;
        float dy = p.y - centroid.y;
        float dz = p.z - centroid.z;
        return sqrtf(dx*dx + dy*dy + dz*dz);
    }
};

struct percentile_kernel {
    const float percentile;
    
    __device__ float operator()(const thrust::tuple<float, int>& t) const;
};
```

### 3.4. Детали реализации

#### 3.4.1. CPU-версия: Метод IQR

```cpp
OutlierRemover::RemovalResult OutlierRemover::remove(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals,
    const Config& config
) {
    RemovalResult result;
    const size_t n = points.rows();
    
    // Шаг 1: Вычисление центроида
    Eigen::VectorXd centroid = points.colwise().mean();
    
    // Шаг 2: Вычисление расстояний до центроида
    std::vector<double> distances(n);
    
    #pragma omp parallel for
    for (size_t i = 0; i < n; ++i) {
        distances[i] = (points.row(i) - centroid.transpose()).norm();
    }
    
    // Шаг 3: Сортировка расстояний
    std::vector<int> sorted_indices(n);
    std::iota(sorted_indices.begin(), sorted_indices.end(), 0);
    std::sort(sorted_indices.begin(), sorted_indices.end(),
        [&distances](int a, int b) { return distances[a] < distances[b]; });
    
    // Шаг 4: Вычисление IQR
    size_t q1_idx = static_cast<size_t>(0.25 * n);
    size_t q3_idx = static_cast<size_t>(0.75 * n);
    double q1 = distances[sorted_indices[q1_idx]];
    double q3 = distances[sorted_indices[q3_idx]];
    double iqr = q3 - q1;
    
    // Шаг 5: Определение границ
    double lower_bound = q1 - config.multiplier * iqr;
    double upper_bound = q3 + config.multiplier * iqr;
    
    // Шаг 6: Фильтрация
    result.valid_indices.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (distances[i] >= lower_bound && distances[i] <= upper_bound) {
            result.valid_indices.push_back(static_cast<int>(i));
        }
    }
    
    // Шаг 7: Создание отфильтрованных матриц
    result.filtered_points.resize(result.valid_indices.size(), points.cols());
    result.filtered_normals.resize(result.valid_indices.size(), normals.cols());
    
    for (size_t i = 0; i < result.valid_indices.size(); ++i) {
        result.filtered_points.row(i) = points.row(result.valid_indices[i]);
        result.filtered_normals.row(i) = normals.row(result.valid_indices[i]);
    }
    
    result.removed_count = n - result.valid_indices.size();
    result.threshold_used = upper_bound;
    
    return result;
}
```

#### 3.4.2. GPU-версия: Метод Z-score

```cpp
OutlierRemover::RemovalResult OutlierRemover::removeGPU(
    const Eigen::MatrixXd& points,
    const Eigen::MatrixXd& normals,
    const Config& config
) {
    // Копирование данных на GPU
    thrust::device_vector<float3> d_points(points.rows());
    thrust::device_vector<float3> d_normals(normals.rows());
    
    // Заполнение device vectors
    for (int i = 0; i < points.rows(); ++i) {
        d_points[i] = make_float3(points(i, 0), points(i, 1), points(i, 2));
    }
    
    // Шаг 1: Вычисление центроида на GPU
    thrust::device_vector<float3> d_centroid(1);
    thrust::reduce(d_points.begin(), d_points.end(), 
        d_centroid.begin(),
        make_float3(0, 0, 0),
        thrust::plus<float3>());
    thrust::transform(d_centroid.begin(), d_centroid.end(), 
        d_centroid.begin(),
        [points](float3 s) { 
            return make_float3(s.x / points.rows(), s.y / points.rows(), s.z / points.rows()); 
        });
    
    // Шаг 2: Вычисление расстояний
    thrust::device_vector<float> d_distances(points.rows());
    thrust::transform(d_points.begin(), d_points.end(),
        d_distances.begin(),
        compute_distance_centroid{d_centroid[0]});
    
    // Шаг 3: Вычисление среднего и дисперсии
    float mean = thrust::reduce(d_distances.begin(), d_distances.end(), 0.0f) / points.rows();
    
    thrust::device_vector<float> d_squared_diff(points.rows());
    thrust::transform(d_distances.begin(), d_distances.end(),
        d_squared_diff.begin(),
        [mean](float d) { return (d - mean) * (d - mean); });
    
    float variance = thrust::reduce(d_squared_diff.begin(), d_squared_diff.end(), 0.0f) / points.rows();
    float stddev = sqrtf(variance);
    
    // Шаг 4: Z-score и фильтрация
    thrust::device_vector<int> d_valid_flags(points.rows());
    thrust::transform(d_distances.begin(), d_distances.end(),
        d_valid_flags.begin(),
        [mean, stddev, config](float d) {
            float z = (d - mean) / stddev;
            return (std::abs(z) <= config.z_threshold) ? 1 : 0;
        });
    
    // Сбор индексов валидных точек
    thrust::device_vector<int> d_valid_indices(points.rows());
    thrust::device_vector<int> d_marker(points.rows());
    thrust::sequence(d_marker.begin(), d_marker.end());
    
    thrust::copy_if(d_marker.begin(), d_marker.end(),
        d_valid_flags.begin(),
        d_valid_indices.begin(),
        [] __device__ (int flag) { return flag == 1; });
    
    // ... копирование результатов обратно на CPU
}
```

### 3.5. Обоснование выбора методов

| Метод | Когда использовать | Обоснование |
|-------|-------------------|-------------|
| **IQR** | Нормальное распределение расстояний | Робастный к выбросам (использует квартили) |
| **Z-score** | Известное распределение расстояний | Быстрый, простой в реализации |
| **LOF** | Неравномерная плотность кластеров | Обнаруживает локальные выбросы |

**Рекомендация:** Начать с IQR как наиболее робастного метода. Z-score использовать для данных с известным распределением. LOF - для сложных случаев с неравномерной плотностью.

### 3.6. Параллелизм

| Компонент | CPU (OpenMP) | GPU (CUDA) |
|-----------|-------------|------------|
| Вычисление центроида | `#pragma omp parallel for` | thrust::reduce |
| Вычисление расстояний | `#pragma omp parallel for` | thrust::transform |
| Сортировка | std::sort (O(n log n)) | thrust::sort |
| Вычисление квартилей | После сортировки (O(1)) | thrust::copy + reduction |
| Фильтрация | `#pragma omp parallel for` | thrust::copy_if |

### 3.7. Критерии приёмки

- [ ] Корректное обнаружение синтетических выбросов (тесты)
- [ ] Сохранение ≥ 95% точек для "чистых" данных
- [ ] Удаление ≥ 90% выбросов для "загрязнённых" данных
- [ ] Время O(m × n + m log m) для CPU
- [ ] Ускорение GPU vs CPU ≥ 5× для m > 10⁴

---

## 4. Компонент 1.1.3: Статистика предобработки

### 4.1. Описание задачи

Сбор и вывод статистики предобработки для мониторинга и отладки.

### 4.2. Метрики

| Метрика | Описание | Единица |
|---------|----------|---------|
| input_point_count | Количество точек на входе | штуки |
| output_point_count | Количество точек на выходе | штуки |
| removed_count | Количество удалённых точек | штуки |
| removed_ratio | Доля удалённых точек | % |
| validation_errors | Количество ошибок валидации | штуки |
| outlier_method | Использованный метод | - |
| threshold_used | Использованный порог | - |

### 4.3. Инструменты

| Инструмент | Обоснование |
|------------|-------------|
| std::chrono | Точное измерение времени |
| nlohmann/json | JSON-формат для вывода |
| fmtlib | Форматированный вывод |

---

## 5. Интеграция с архитектурой проекта

### 5.1. Позиция в пайплайне

```
┌─────────────────────────────────────────────────────────────────┐
│                        ПОТОК ДАННЫХ                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────────────────────────────┐   │
│  │   Step 0     │───>│          Step 1.1: PREPROCESSING      │   │
│  │ Data Loading │    │                                      │   │
│  │              │    │  ┌─────────────┐  ┌─────────────┐    │   │
│  │ points.csv   │    │  │ 1.1.1       │──>│ 1.1.2       │    │   │
│  │ normals.csv  │    │  │ Validation  │    │ Outlier     │    │   │
│  │ tolerance    │    │  └─────────────┘    │ Removal     │    │   │
│  └──────────────┘    │                     └─────────────┘    │   │
│                       │                           │            │
│                       v                           v            │
│                       └───────────────────────────┘            │
│                                   │                             │
│                                   v                             │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                      Step 1.2: AXES SELECTION              │  │
│  └───────────────────────────────────────────────────────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2. Интерфейсы

```cpp
// Файл: src/step1/preprocessor.hpp
#pragma once

#include <Eigen/Dense>
#include <memory>

namespace step1 {

struct PreprocessingResult {
    Eigen::MatrixXd points;
    Eigen::MatrixXd normals;
    std::vector<int> valid_indices;
    
    struct Statistics {
        size_t input_count;
        size_t output_count;
        size_t removed_count;
        double removed_ratio;
        size_t validation_errors;
        std::string outlier_method;
        double threshold;
        double preprocessing_time_ms;
    } statistics;
};

class DataPreprocessor {
public:
    struct Config {
        // Валидация
        bool enable_validation = true;
        float nan_threshold = 1e-6f;
        
        // Удаление выбросов
        bool enable_outlier_removal = true;
        enum class OutlierMethod { IQR, Z_SCORE, LOF } method = OutlierMethod::IQR;
        double iqr_multiplier = 1.5;
        double z_threshold = 3.0;
        int lof_k = 10;
        double lof_threshold = 2.0;
    };
    
    explicit DataPreprocessor(const Config& config);
    PreprocessingResult process(
        const Eigen::MatrixXd& points,
        const Eigen::MatrixXd& normals
    );
    
private:
    Config config_;
};

}  // namespace step1
```

### 5.3. CMake зависимости

```cmake
# Требования для подшага 1.1
find_package(Eigen3 REQUIRED)
find_package(OpenMP REQUIRED)  # Для CPU параллелизма

# Опционально: CUDA
find_package(CUDA REQUIRED OPTIONAL_COMPONENTS thrust)

# Требования к компилятору
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
```

---

## 6. Тестирование

### 6.1. Unit-тесты

| Тест | Описание | Ожидаемый результат |
|------|----------|-------------------|
| Validation_NaN | Точки с NaN | Ошибка валидации |
| Validation_Empty | Пустая матрица | Ошибка валидации |
| Validation_DimMismatch | Несовпадение размеров | Ошибка валидации |
| Outlier_IQR_2D | Синтетические выбросы в 2D | Корректное удаление |
| Outlier_ZScore_3D | Синтетические выбросы в 3D | Корректное удаление |
| Outlier_LOF_Complex | Неравномерная плотность | Корректное удаление |
| Performance_10k | m=10⁴ точки | Время < 100 мс |
| Performance_100k | m=10⁵ точки | Время < 1 сек |

### 6.2. Инструменты тестирования

| Инструмент | Версия | Обоснование |
|------------|--------|-------------|
| Google Test | 1.11+ | Стандарт для C++, интеграция с CMake |
| Valgrind | 3.17+ | Проверка утечек памяти |
| cuda-memcheck | Part of CUDA | Проверка памяти GPU |

---

## 7. Оценка производительности

### 7.1. Сложность алгоритмов

| Операция | CPU (OpenMP) | GPU (CUDA) |
|----------|--------------|-------------|
| Валидация | O(m × n) | O(m × n) с параллелизмом |
| Центроид | O(m × n) | O(m × n) с reduction |
| Расстояния | O(m × n) | O(m × n) с transform |
| Сортировка | O(m log m) | O(m log m) с thrust |
| Фильтрация | O(m) | O(m) с copy_if |

### 7.2. Оценка времени выполнения

| Размер данных | CPU (сек) | GPU (сек) | Ускорение |
|--------------|-----------|-----------|-----------|
| m = 10³ | 0.001 | 0.005 | 0.2× |
| m = 10⁴ | 0.01 | 0.01 | 1× |
| m = 10⁵ | 0.1 | 0.02 | 5× |
| m = 10⁶ | 1.0 | 0.1 | 10× |

**Примечание:** GPU эффективен для m > 10⁴. Для меньших данных накладные расходы на копирование превышают выигрыш от параллелизма.

---

## 8. Риски и их митигация

| Риск | Вероятность | Влияние | Митигация |
|------|-------------|---------|-----------|
| Все точки определены как выбросы | Низкая | Высокое | Минимальный порог покрытия (95%) |
| CUDA out of memory | Средняя | Высокое | CPU fallback, очистка кэша |
| Нестабильные результаты | Низкая | Среднее | Deterministic seeding |
| Деление на 0 в Z-score | Низкое | Среднее | Проверка stddev > 0 |

---

## 9. Чеклист реализации

### 9.1. Файлы для создания

- [ ] `src/step1/preprocessor.hpp` - Интерфейс препроцессора
- [ ] `src/step1/preprocessor.cpp` - CPU-реализация
- [ ] `src/step1/preprocessor_cuda.cu` - GPU-реализация (опционально)
- [ ] `src/step1/preprocessor.hpp` - GPU-ядерные функции
- [ ] `tests/test_preprocessor.cpp` - Unit-тесты

### 9.2. Файлы для модификации

- [ ] `CMakeLists.txt` - Добавление исходников
- [ ] `src/step1/step1_pipeline.cpp` - Интеграция препроцессора
- [ ] `src/data_loading/types.hpp` - Добавление типов для конфигурации

### 9.3. Критерии готовности

- [ ] Код компилируется с `-Wall -Wextra -Werror`
- [ ] Все unit-тесты проходят
- [ ] Нет утечек памяти (Valgrind)
- [ ] Производительность соответствует оценкам
- [ ] Doxygen-комментарии добавлены

---

## 10. Заключение

Подшаг 1.1 является критически важным для корректности всего алгоритма. Валидация данных предотвращает ошибки на раннем этапе, а удаление выбросов обеспечивает соответствие входных данных математической модели из статей. Выбор методов (IQR, Z-score) и инструментов (Eigen, OpenMP, CUDA) обоснован требованиями производительности и робастности.

**Рекомендация:** Начать с CPU-реализации на Eigen/OpenMP, провести тестирование на реальных данных, затем добавить GPU-оптимизацию при необходимости (m > 10⁴).
