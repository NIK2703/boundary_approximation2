# Детальный подплан реализации шага 1.1 (CUDA)

## 1. Введение

### 1.1 Цель документа
Данный документ содержит детальный план реализации подшага 1.1 (Предобработка данных) с использованием CUDA для параллельных вычислений на GPU.

### 1.2 Контекст из статей С.В. Зыкина

**Из статьи 1 ("Представление результатов анализа данных в многомерном пространстве параметров"):**
- Результаты анализа данных представляются областями в многомерном Евклидовом пространстве Eₙ
- Области Ωᵢ (i=1,N) должны удовлетворять свойствам:
  - Свойство 1: Объединение всех областей покрывает всё пространство
  - Свойство 2: Области разделяются границами Γᵢⱼ размерности n-1
- Границы Γᵢⱼ задаются с погрешностью Δᵢⱼ, что требует предобработки данных

**Из статьи 2 ("Идентификация областей по значениям параметров в многомерном пространстве"):**
- Перед идентификацией области необходимо проверить корректность входных данных
- Алгоритм идентификации использует проекции Wₗₓ вдоль координат
- Погрешность данных напрямую влияет на корректность результатов

**Из статьи 3 ("Модель представления данных кластерного анализа"):**
- Области Θᵢ являются основой модели данных
- Θᵢ ⋂ Θⱼ = Υᵢⱼ, где Υᵢⱼ — границы размерности n-1
- Каждая граница имеет погрешность определения Δᵢⱼ

### 1.3 Задачи подшага 1.1

| Подраздел | Описание | Приоритет |
|-----------|----------|-----------|
| 1.1.1 | Валидация контрольных точек | Высокий |
| 1.1.2 | Удаление выбросов | Высокий |

---

## 2. 1.1.1 Валидация контрольных точек

### 2.1 Описание задачи
Проверка корректности входных данных перед началом обработки:
- Проверка на NaN/Inf значения
- Проверка нахождения точек в допустимом диапазоне (bounding box)
- Проверка количества точек (достаточность данных)

### 2.2 Анализ алгоритма

#### 2.2.1 Проверка NaN/Inf

**Последовательный алгоритм (CPU):**
```
Для каждой точки p[i]:
    Для каждого измерения d:
        Если isNaN(p[i][d]) или isInf(p[i][d]):
            Ошибка: Некорректное значение
```

**Параллельный алгоритм (CUDA):**
```
Параллельно для каждой точки p[i]:
    Параллельно для каждого измерения d:
        Проверить isNaN/isInf
        Записать флаг ошибки в shared memory
    Редукция: если есть ошибка -> атомарная запись в глобальную память
```

#### 2.2.2 Проверка bounding box

**CPU (последовательный):**
```
min[d] = +inf, max[d] = -inf для всех d
Для каждой точки p[i]:
    Для каждого измерения d:
        min[d] = min(min[d], p[i][d])
        max[d] = max(max[d], p[i][d])

Для каждой точки p[i]:
    Для каждого измерения d:
        Если p[i][d] < min[d] или p[i][d] > max[d]:
            Ошибка: Точка вне bounding box
```

**CUDA (параллельный):**
```
Kernel 1: Параллельное вычисление min/max (parallel reduction)
    blockDim.x = 256, gridDim.x = ceil(n_points / 256)
    Каждый блок вычисляет локальные min/max
    Редукция между блоками -> глобальные min/max

Kernel 2: Параллельная проверка bounding box
    blockDim.x = 256, gridDim.x = ceil(n_points / 256)
    Каждый поток проверяет одну точку
    Атомарная запись количества ошибок
```

### 2.3 Инструменты CUDA

| Инструмент | Назначение | Обоснование |
|------------|------------|-------------|
| `cudaMemcpy` | Копирование данных CPU→GPU и обратно | Базовый механизм передачи данных |
| `cudaMemcpyAsync` | Асинхронное копирование с overlap вычислений | Уменьшение latency при больших данных |
| `cudaMalloc` | Выделение памяти на GPU | Базовый механизм аллокации |
| `cudaOccupancyMaxPotentialBlockSize` | Оптимизация occupancy | Максимизация использования GPU |
| `__syncthreads()` | Синхронизация внутри блока | Координация доступа к shared memory |
| `atomicAdd` | Атомарные операции | Безопасная редукция при параллельном доступе |
| `__shfl_down_sync` | Warp-level редукция | Быстрая редукция внутри warp без shared memory |
| `thrust::device_vector` | STL-подобные контейнеры | Удобство разработки, автоматическое управление памятью |

### 2.4 Детализация реализации

#### 2.4.1 Kernel: Проверка NaN/Inf

```cuda
__global__ void validate_nan_inf_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    int* error_count
) {
    extern __shared__ int flags[];  // flags[blockDim.x]

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    // Инициализация
    flags[tid] = 0;

    if (idx < n_points) {
        for (int d = 0; d < n_dimensions; ++d) {
            double val = points[idx * n_dimensions + d];
            if (std::isnan(val) || std::isinf(val)) {
                flags[tid] = 1;
                break;
            }
        }
    }
    __syncthreads();

    // Редукция внутри блока (tree reduction)
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            flags[tid] += flags[tid + s];
        }
        __syncthreads();
    }

    // Запись результата блока
    if (tid == 0) {
        atomicAdd(error_count, flags[0]);
    }
}
```

**Обоснование:**
- Использование `extern __shared__` для экономии глобальной памяти
- Tree reduction для O(log n) сложности внутри блока
- `atomicAdd` для безопасного суммирования между блоками
- Break при первой ошибке для раннего выхода

#### 2.4.2 Kernel: Вычисление bounding box (parallel reduction)

```cuda
__global__ void compute_bounding_box_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    double* min_bound,
    double* max_bound
) {
    // Каждый блок обрабатывает одну размерность
    int dim = blockIdx.x;
    if (dim >= n_dimensions) return;

    // Инициализация через первый поток
    if (threadIdx.x == 0) {
        min_bound[dim] = 1e100;
        max_bound[dim] = -1e100;
    }
    __syncthreads();

    // Параллельное чтение и обновление
    for (int i = threadIdx.x; i < n_points; i += blockDim.x) {
        double val = points[i * n_dimensions + dim];

        // Атомарные операции для min/max
        double old_min = atomicMin(
            (unsigned long long*)&min_bound[dim],
            *(unsigned long long*)&val
        );
        double old_max = atomicMax(
            (unsigned long long*)&max_bound[dim],
            *(unsigned long long*)&val
        );
    }
}
```

**Обоснование:**
- 1D grid с блоками по размерностям (не по точкам)
- `atomicMin`/`atomicMax` для безопасного обновления (используем bit casting для unsigned long long)
- Альтернатива: использование shared memory + one-pass reduction

#### 2.4.3 Kernel: Проверка bounding box

```cuda
__global__ void validate_bounding_box_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    const double* min_bound,
    const double* max_bound,
    int* invalid_indices,
    int* invalid_count
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    for (int d = 0; d < n_dimensions; ++d) {
        double val = points[idx * n_dimensions + d];
        if (val < min_bound[d] || val > max_bound[d]) {
            // Запись индекса в массив невалидных
            int pos = atomicAdd(invalid_count, 1);
            invalid_indices[pos] = idx;
            return;
        }
    }
}
```

**Обоснование:**
- Атомарная запись для создания списка невалидных точек
- Early return после первой ошибки в измерении
- `invalid_count` используется для определения количества невалидных точек

### 2.5 Критерии успешности

| Критерий | Значение |
|----------|----------|
| Корректность | 100% совпадение с CPU валидацией |
| Производительность | Ускорение ≥10x при n>10⁵ точек |
| Покрытие тестами | Все граничные случаи |

---

## 3. 1.1.2 Удаление выбросов

### 3.1 Обзор методов

#### 3.1.1 Метод IQR (Interquartile Range)

**Описание:**
- Q1 — 25-й перцентиль (первый квартиль)
- Q3 — 75-й перцентиль (третий квартиль)
- IQR = Q3 - Q1
- Выброс: значение < Q1 - k·IQR или > Q3 + k·IQR (k=1.5 по умолчанию)

**Применимость:**
- ✅ Работает для одномерных распределений
- ⚠️ Для многомерных данных требуется предварительная проекция
- ✅ Устойчив к экстремальным значениям (робастный)

#### 3.1.2 Метод Z-score

**Описание:**
- μ — среднее значение
- σ — стандартное отклонение
- Z = (x - μ) / σ
- Выброс: |Z| > threshold (обычно 3)

**Применимость:**
- ✅ Быстрый расчёт
- ⚠️ Чувствителен к выбросам (среднее/σ сдвигаются)
- ✅ Хорош для нормальных распределений

#### 3.1.3 Метод LOF (Local Outlier Factor)

**Описание:**
- LRD — local reachability density
- LOF — отношение средней LRD соседей к LRD точки
- Выброс: LOF > threshold (обычно 1.5)

**Применимость:**
- ✅ Обнаружение локальных выбросов
- ✅ Работает для многомерных данных
- ⚠️ Высокая вычислительная сложность O(n²)

### 3.2 Детализация реализации IQR на CUDA

#### 3.2.1 Kernel: Параллельная сортировка (thrust::sort)

```cpp
thrust::device_vector<double> distances(n_points);

// Шаг 1: Вычисление расстояний до центроида
thrust::transform(
    points.begin(), points.end(),
    thrust::make_constant_iterator(centroid),
    distances.begin(),
    [](const Point& p, const Point& c) {
        return sqrt(dot(p - c, p - c));
    }
);

// Шаг 2: Параллельная сортировка
thrust::sort(distances.begin(), distances.end());

// Шаг 3: Копирование на CPU для квартилей
std::vector<double> h_distances = distances;
double q1 = h_distances[n / 4];
double q3 = h_distances[3 * n / 4];
```

**Обоснование:**
- Thrust использует radix sort для small types (float/double)
- O(n log n) гарантированная сложность
- Автоматическое управление памятью

#### 3.2.2 Kernel: Идентификация выбросов IQR

```cuda
__global__ void identify_outliers_iqr_kernel(
    const double* distances,
    int n_points,
    double q1,
    double q3,
    double iqr,
    double multiplier,
    int* is_outlier
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    double lower = q1 - multiplier * iqr;
    double upper = q3 + multiplier * iqr;

    is_outlier[idx] = (distances[idx] < lower || distances[idx] > upper) ? 1 : 0;
}
```

**Обоснование:**
- Простой parallel-for без синхронизации
- Каждый поток обрабатывает одну точку
- 100% parallel efficiency

### 3.3 Детализация реализации Z-score на CUDA

#### 3.3.1 Kernel: Параллельное вычисление среднего

```cuda
__global__ void compute_mean_kernel(
    const double* data,
    int n,
    double* partial_sum,
    double* result
) {
    extern __shared__ double sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    sdata[tid] = (i < n) ? data[i] : 0.0;
    __syncthreads();

    // Параллельная редукция (суммирование)
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}
```

#### 3.3.2 Kernel: Параллельное вычисление дисперсии

```cuda
__global__ void compute_variance_kernel(
    const double* data,
    int n,
    double mean,
    double* partial_sq_sum,
    double* result
) {
    extern __shared__ double sdata[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    double diff = (i < n) ? (data[i] - mean) * (data[i] - mean) : 0.0;
    sdata[tid] = diff;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(result, sdata[0]);
    }
}
```

**Обоснование:**
- Two-pass method: сначала среднее, потом дисперсия
- shared memory для кэширования данных
- atomicAdd для агрегации между блоками

#### 3.3.3 Kernel: Вычисление Z-score

```cuda
__global__ void compute_zscores_kernel(
    const double* data,
    int n,
    double mean,
    double stddev,
    double* zscores
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    zscores[idx] = (stddev > 0) 
        ? fabs((data[idx] - mean) / stddev) 
        : 0.0;
}
```

### 3.4 Детализация реализации LOF на CUDA

#### 3.4.1 Сложность и проблемы

**Проблема O(n²) сложности:**
- LOF требует вычисления расстояний между всеми парами точек
- При n=10⁴: 10⁸ пар
- При n=10⁵: 10¹⁰ пар (требует оптимизации)

**Оптимизация:**
1. **KD-дерево на GPU** — уменьшение до O(n log n)
2. **Approximate Nearest Neighbors** — ограничение количества соседей
3. **Batch processing** — обработка пачками для экономии памяти

#### 3.4.2 Kernel: Вычисление k-расстояний

```cuda
__global__ void compute_k_distances_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    int k,
    double* k_distances
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    // Вычисление расстояний до всех других точек
    double* distances = new double[n_points];

    #pragma unroll
    for (int j = 0; j < n_points; ++j) {
        if (j == idx) {
            distances[j] = 1e20;  // Бесконечность
            continue;
        }

        double dist_sq = 0.0;
        for (int d = 0; d < n_dimensions; ++d) {
            double diff = points[idx * n_dimensions + d] 
                        - points[j * n_dimensions + d];
            dist_sq += diff * diff;
        }
        distances[j] = sqrt(dist_sq);
    }

    // nth_element для k-го наименьшего
    std::nth_element(distances, distances + k, distances + n_points);
    k_distances[idx] = distances[k];

    delete[] distances;
}
```

**Обоснование:**
- `std::nth_element` — O(n) в среднем
- Динамическая память (reg memory ограничен)
- Можно заменить на parallel selection для лучшей производительности

#### 3.4.3 Kernel: Вычисление reachability distance

```cuda
__global__ void compute_reachability_kernel(
    const double* points,
    int n_points,
    int n_dimensions,
    const double* k_distances,
    int k,
    double* reachability  // [n_points * n_points]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // Точка A
    int j = blockIdx.y;                               // Точка B

    if (idx >= n_points || j >= n_points) return;
    if (idx == j) return;

    // Расстояние между точками A и B
    double dist = 0.0;
    for (int d = 0; d < n_dimensions; ++d) {
        double diff = points[idx * n_dimensions + d] 
                    - points[j * n_dimensions + d];
        dist += diff * diff;
    }
    dist = sqrt(dist);

    // reachability distance = max(actual_dist, k_distance_of_neighbor)
    reachability[idx * n_points + j] = max(dist, k_distances[j]);
}
```

**Обоснование:**
- 2D grid для обработки матрицы reachability
- Требует n² памяти (проблема при больших n)
- Альтернатива: вычисление на лету при LRD вычислении

#### 3.4.4 Kernel: Вычисление LOF

```cuda
__global__ void compute_lof_kernel(
    const double* lrd,
    int n_points,
    int k,
    double* lof_scores
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    // Для реальной реализации нужно найти k-NN и усреднить их LRD
    // Здесь упрощённая версия

    double sum_lrd_neighbors = 0.0;
    int count = 0;

    // Упрощённо: все точки кроме себя
    for (int j = 0; j < n_points; ++j) {
        if (j != idx) {
            sum_lrd_neighbors += lrd[j];
            count++;
        }
    }

    if (lrd[idx] > 0 && count > 0) {
        lof_scores[idx] = (sum_lrd_neighbors / count) / lrd[idx];
    } else {
        lof_scores[idx] = 1.0;  // Нормальное значение
    }
}
```

### 3.5 Удаление выбросов из набора данных

#### 3.5.1 Kernel: Компактация (удаление выбросов)

```cuda
__global__ void compact_points_kernel(
    const double* points,
    const int* is_outlier,
    int n_points,
    int n_dimensions,
    double* compacted_points,
    int* valid_indices,
    int* n_valid
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_points) return;

    if (is_outlier[idx] == 0) {
        int pos = atomicAdd(n_valid, 1);
        valid_indices[pos] = idx;

        // Копирование данных
        for (int d = 0; d < n_dimensions; ++d) {
            compacted_points[pos * n_dimensions + d] 
                = points[idx * n_dimensions + d];
        }
    }
}
```

**Обоснование:**
- Двухпроходной алгоритм: сначала считаем, потом пишем
- atomicAdd для безопасной записи в позицию
- Сохранение mapping для отладки/трассировки

### 3.6 Инструменты CUDA

| Инструмент | Назначение | Обоснование |
|------------|------------|-------------|
| `thrust::sort` | Параллельная сортировка | O(n log n), автоматическое управление памятью |
| `thrust::reduce` | Параллельная редукция | Оптимизированные алгоритмы |
| `thrust::transform` | Параллельное преобразование | Элемент-wise операции |
| `thrust::copy_if` | Фильтрация по условию | Удобное удаление выбросов |
| `cub::DeviceRadixSort` | Быстрая сортировка | Низкоуровневый контроль |
| `cub::DeviceReduce` | Оптимизированная редукция | Лучшая производительность |
| `cudaOccupancyMaxPotentialBlockSize` | Оптимизация occupancy | Настройка block size |
| `cudaFuncSetCacheConfig` | Настройка кэша | Оптимизация shared/const cache |

### 3.7 Критерии успешности

| Критерий | IQR | Z-score | LOF |
|----------|-----|---------|-----|
| Корректность | 100% | 100% | 95% (аппроксимация) |
| Ускорение vs CPU | ≥10x | ≥15x | ≥5x |
| Память GPU | O(n) | O(n) | O(n²) — проблема |

---

## 4. Интеграция в существующую архитектуру

### 4.1 Структура файлов

```
src/
├── cuda/
│   ├── cuda_outlier_kernels.cuh    # CUDA kernels (уже создан)
│   ├── cuda_validator.hpp          # CUDA валидатор
│   ├── cuda_validator.cpp
│   ├── cuda_outlier_remover.hpp    # CUDA удалитель выбросов
│   └── cuda_outlier_remover.cpp
├── data_loading/
│   ├── data_validator.hpp          # CPU валидатор (существует)
│   ├── data_validator.cpp
│   ├── outlier_remover.hpp         # CPU удалитель (существует)
│   └── outlier_remover.cpp
│   └── data_preprocessor.hpp       # CPU препроцессор (существует)
```

### 4.2 Класс CudaDataValidator

```cpp
class CudaDataValidator {
public:
    struct ValidationResult {
        bool is_valid;
        std::vector<int> invalid_indices;
        std::vector<std::string> error_messages;
        double validation_time_ms;
    };

    ValidationResult validate(
        const Eigen::MatrixXd& points,
        const ValidationConfig& config
    );

private:
    bool check_cuda_device();
    void validate_nan_inf(const double* d_points, int n, int* error_count);
    void compute_bounding_box(const double* d_points, int n, int d, 
                              double* min_b, double* max_b);
    bool validate_bounding_box(const double* d_points, int n, int d,
                                const double* min_b, const double* max_b,
                                int* invalid_count);
};
```

### 4.3 Класс CudaOutlierRemover

```cpp
class CudaOutlierRemover {
public:
    enum class Method { IQR, Z_SCORE, LOF };

    struct OutlierRemovalResult {
        Eigen::MatrixXd filtered_points;
        std::vector<int> removed_indices;
        size_t removed_count;
        double processing_time_ms;
        Method method_used;
    };

    OutlierRemovalResult remove_outliers(
        const Eigen::MatrixXd& points,
        const OutlierRemovalConfig& config
    );

private:
    Method detect_optimal_method(const Eigen::MatrixXd& points);
    void compute_centroid(const double* d_points, int n, int d, double* centroid);
    void compute_distances(const double* d_points, int n, int d,
                           const double* centroid, double* distances);
    void apply_iqr(const double* distances, int n, int* is_outlier,
                   double q1, double q3, double iqr, double multiplier);
    void apply_zscore(const double* distances, int n, int* is_outlier,
                     double mean, double stddev, double threshold);
    void apply_lof(const double* d_points, int n, int d, int* is_outlier,
                   int k, double threshold);
    void compact(const double* d_points, const int* is_outlier,
                 int n, int d, double* compacted, int* valid_indices,
                 int* n_valid);
};
```

### 4.4 Выбор между CPU и GPU

```cpp
class DataPreprocessor {
public:
    struct Config {
        bool use_gpu_if_available;
        size_t gpu_threshold_points;  // Минимум точек для GPU
        int cuda_device_id;
    };

    PreprocessingResult process(const Eigen::MatrixXd& points) {
        // Проверка возможности использования GPU
        if (config.use_gpu_if_available && 
            points.rows() >= config.gpu_threshold_points &&
            cuda_available_) {
            return process_gpu(points);
        } else {
            return process_cpu(points);
        }
    }

private:
    bool cuda_available_;
    Config config;
    std::unique_ptr<CudaDataValidator> cuda_validator_;
    std::unique_ptr<CudaOutlierRemover> cuda_outlier_remover_;
    std::unique_ptr<DataValidator> cpu_validator_;
    std::unique_ptr<OutlierRemover> cpu_outlier_remover_;
};
```

---

## 5. Конфигурация CMake для CUDA

### 5.1 Проверка CUDA

```cmake
# Проверка CUDA
find_package(CUDA REQUIRED)

# Минимальная версия CUDA
cmake_minimum_required(VERSION 3.18)
set(CUDA_MIN_VERSION 11.0)

# Проверка версии
if(CUDA_VERSION VERSION_LESS ${CUDA_MIN_VERSION})
    message(FATAL_ERROR "CUDA ${CUDA_MIN_VERSION} or higher is required")
endif()
```

### 5.2 Компиляция CUDA файлов

```cmake
# Файлы CUDA
set(CUDA_SOURCES
    src/cuda/cuda_validator.cu
    src/cuda/cuda_outlier_remover.cu
)

# Оптимизации CUDA
set(CUDA_NVCC_FLAGS
    ${CUDA_NVCC_FLAGS}
    -O3
    -arch=sm_${CUDA_COMPUTE_CAPABILITY}
    -Xcompiler -Wall,-Wextra
    -use_fast_math
    -O3
)

# Для Maxwell и выше (GTX 750, 900, 1000 series)
if(CUDA_VERSION VERSION_GREATER_EQUAL 8.0)
    list(APPEND CUDA_NVCC_FLAGS -gencode arch=compute_61,code=sm_61)
endif()

# Для Volta и выше (GTX 1000 series и выше)
if(CUDA_VERSION VERSION_GREQUAL 9.0)
    list(APPEND CUDA_NVCC_FLAGS -gencode arch=compute_70,code=sm_70)
endif()

# Компиляция
cuda_add_executable(step1_cuda_test
    ${CUDA_SOURCES}
    src/main.cpp
)
```

### 5.3 Link библиотек

```cmake
# Thrust (встроен в CUDA SDK)
find_package(Thrust REQUIRED)

# CUB (CUDA Unfold, встроен в CUDA)
find_package(CUB REQUIRED)

target_link_libraries(step1_cuda_test
    ${CUDA_LIBRARIES}
    ${CUDA_CUBLAS_LIBRARIES}
    ${CUDA_NPP_LIBRARIES}
    Eigen3::Eigen
)
```

---

## 6. Тестирование

### 6.1 Unit-тесты для CUDA

```cpp
TEST(CudaDataValidatorTest, NanInfDetection) {
    Eigen::MatrixXd points(100, 3);
    // ... заполнение тестовыми данными ...

    CudaDataValidator validator;
    auto result = validator.validate(points, config);

    EXPECT_TRUE(result.is_valid);
    EXPECT_EQ(result.invalid_indices.size(), 0);
}

TEST(CudaOutlierRemoverTest, IqrMethod) {
    Eigen::MatrixXd points = generate_test_data();

    CudaOutlierRemover remover;
    auto result = remover.remove_outliers(
        points,
        OutlierRemovalConfig::iqr(1.5)
    );

    // Проверка совпадения с CPU реализацией
    auto cpu_result = cpu_remover.remove_outliers(
        points,
        OutlierRemovalConfig::iqr(1.5)
    );

    EXPECT_EQ(result.removed_count, cpu_result.removed_count);
    EXPECT_EQ(result.removed_indices, cpu_result.removed_indices);
}
```

### 6.2 Тесты производительности

```cpp
TEST_P(PerformanceTest, GpuSpeedup) {
    auto points = generate_large_dataset(GetParam());  // 1e4 - 1e6 точек

    auto start_cpu = std::chrono::high_resolution_clock::now();
    auto cpu_result = cpu_preprocessor.process(points);
    auto end_cpu = std::chrono::high_resolution_clock::now();

    auto start_gpu = std::chrono::high_resolution_clock::now();
    auto gpu_result = gpu_preprocessor.process(points);
    auto end_gpu = std::chrono::high_resolution_clock::now();

    double cpu_time = duration_cast<ms>(end_cpu - start_cpu).count();
    double gpu_time = duration_cast<ms>(end_gpu - start_gpu).count();

    EXPECT_GT(cpu_time / gpu_time, 5.0);  // Минимум 5x ускорение
}
```

---

## 7. Оценка времени реализации

| Компонент | Оценка времени | Зависимости |
|-----------|----------------|-------------|
| CUDA настройка CMake | 2 часа | Проверка версии CUDA |
| CudaDataValidator | 4 часа | Копирование данных, kernels |
| CudaOutlierRemover IQR | 4 часа | sort, редукция |
| CudaOutlierRemover Z-score | 2 часа | Простые kernels |
| CudaOutlierRemover LOF | 8 часов | Сложный O(n²) алгоритм |
| Интеграция | 4 часа | DataPreprocessor |
| Тесты | 6 часов | Google Test, генерация данных |
| **Итого** | **~30 часов** | |

---

## 8. Риски и mitigation

| Риск | Вероятность | Влияние | Mitigation |
|------|-------------|---------|------------|
| GPU память недостаточна | Среднее | Высокое | Проверка перед аллокацией |
| CUDA версия несовместима | Низкое | Высокое | Минимальные требования CUDA 11.0 |
| Нестабильность kernel | Среднее | Среднее | Graceful fallback на CPU |
| Производительность хуже CPU | Низкое | Среднее | Threshold для переключения |
| Numerical differences | Среднее | Низкое | Толерантность в тестах |

---

## 9. Заключение

Реализация CUDA версии шага 1.1 позволит:
1. ✅ Ускорить валидацию данных в 10-50x
2. ✅ Ускорить удаление выбросов в 5-20x
3. ✅ Обеспчить масштабирование до 10⁶+ точек

**Рекомендация:** Начать с IQR и Z-score методов, LOF оставить для будущей оптимизации.
