# Формат входных данных для пайплайна смешанной аппроксимации

## 1. Обзор

Пайплайн метода смешанной аппроксимации границ требует входных данных, описывающих:
- Контрольные точки (результаты кластерного/дискриминантного анализа)
- Нормали к границам (опционально, может вычисляться)
- Параметры погрешности Δᵢⱼ
- Конфигурацию алгоритма

**Рекомендуемый формат**: YAML для конфигурации + CSV для табличных данных (точки, нормали)

---

## 2. Требуемые входные данные

### 2.1. Конфигурационный файл (config.yaml)

Главный конфигурационный файл в формате YAML, содержащий все параметры пайплайна.

**Структура**:

```yaml
# Общие параметры пайплайна
pipeline:
  n_dimensions: 5                    # Размерность пространства E_n (обязательно)
  random_seed: 42                    # Для воспроизводимости (опционально, по умолчанию 42)
  checkpoint_dir: ./checkpoints      # Директория для чекпоинтов (опционально)
  resume: false                      # Возобновить из чекпоинта (опционально, по умолчанию false)
  error_policy: tolerant             # strict|tolerant|ignore (опционально, по умолчанию tolerant)
  log_level: info                    # debug|info|warning|error (опционально, по умолчанию info)

# Шаг 1: Инициализация
step1:
  clustering:
    method: dbscan                  # dbscan|kmeans|meanshift (обязательно)
    eps: 0.5                        # Для DBSCAN: максимальное расстояние между точками в одном кластере
    min_samples: 10                 # Для DBSCAN: минимальное число точек в кластере
    k: 5                            # Для K-means: число кластеров
    bandwidth: 1.0                  # Для Mean-Shift: ширина ядра
  axes:
    method: conditional_variance    # variance|conditional_variance (обязательно)
    bins: 10                        # Количество бинов для условной вариации (опционально, по умолчанию 10)
    validation: true                # Включить валидацию осей (обязательно)
    validation_tolerance: 1e-6      # Допуск при валидации (опционально, по умолчанию 1e-6)

# Шаг 2: Аппроксимация
step2:
  lambda: 1.0                       # Вес J₁ (отклонение от нормалей) (обязательно)
  mu: 1.0                           # Вес J₃ (погрешность) (обязательно)
  max_attempts: 5                   # Максимум попыток усложнения (опционально, по умолчанию 5)
  auto_select_type: true            # Автоматический выбор типа аппроксимации (обязательно)
  max_degree: 5                     # Максимальная степень полинома (опционально, по умолчанию 5)
  max_rbf_centers: 50               # Максимальное число RBF центров (опционально, по умолчанию 50)
  tolerance: 1e-3                   # Допуск для верификации (опязательно)
  approximation_types:
    - POLY_RBF                      # Доступные типы (можно ограничить)
    - BSPLINE
    - HIGH_DEG_POLY
    - PURE_RBF

# Шаг 3: Пост-обработка
step3:
  remove_parallel: true             # Удалять параллельные границы (обязательно)
  merge_similar: true               # Объединять похожие границы (обязательно)
  similarity_tolerance: 1.0e-4      # Допуск при объединении (опционально, по умолчанию 1e-4)
  remove_sparse: true               # Удалять разреженные узлы (обязательно)
  min_points: 3                     # Минимальное число точек в узле (опционально, по умолчанию 3)
  check_consistency: true           # Проверять глобальную согласованность (обязательно)
  consistency_tolerance: 1.0e-3     # Допуск при проверке согласованности (опционально, по умолчанию 1e-3)

# Шаг 4: Идентификация (для тестирования)
step4:
  strict_mode: false                # Строгий режим (выбрасывать исключения) (опционально)
  boundary_tolerance: 1.0e-6        # Допуск при проверке на границе (опционально, по умолчанию 1e-6)
  k_blurred: 0.1                    # Параметр k для проверки k-размытости (опционально, по умолчанию 0.1)

# Параметры k-размытости (если проверяется)
k_blurred_check:
  enabled: true                     # Включить проверку (обязательно)
  k_value: 0.1                      # Значение параметра k (в тех же единицах, что координаты)
  quick_identification: true        # Использовать быструю идентификацию (обязательно)
  fail_action: warn                 # Действие при неудаче: warn|error|ignore (опционально, по умолчанию warn)

# Входные файлы (пути относительно config.yaml)
input_files:
  points: data/points.csv           # Файл с контрольными точками (обязательно)
  normals: data/normals.csv         # Файл с нормалями (опционально)
  tolerance_zones: data/tolerance_zones.csv  # Файл с зонами погрешности (опционально)
  metadata: data/metadata.json      # Метаданные (опционально)

# Выходные файлы
output_files:
  graph: output/final_graph.bin     # Финальный граф (обязательно)
  identification_api: output/identification_api.bin  # API для идентификации (обязательно)
  report: output/report.txt         # Отчёт (опционально)
  statistics: output/stats.csv      # Статистика (опционально)
```

---

## 3. Формат контрольных точек (points.csv)

**Формат**: CSV с разделителем-запятой, кодировка UTF-8

**Структура**:

| Column | Type | Description | Required |
|--------|------|-------------|----------|
| id | integer | Уникальный идентификатор точки | Да |
| x1 | float | Координата по первой оси (или оси l₁) | Да |
| x2 | float | Координата по второй оси | Да |
| ... | ... | ... | Да (все n_dimensions координат) |
| xn | float | Координата по n-й оси | Да |
| cluster_id | integer | Идентификатор кластера/области Θᵢ (из кластеризации) | Да |
| weight | float | Вес точки (опционально, по умолчанию 1.0) | Нет |

**Пример** (n_dimensions=3):

```csv
id,x1,x2,x3,cluster_id,weight
0,1.2,3.4,0.8,0,1.0
1,1.5,3.6,0.9,0,1.0
2,4.1,2.3,1.7,1,1.0
3,4.3,2.5,1.9,1,1.0
4,2.8,4.1,2.2,2,0.8
```

**Примечания**:
- `cluster_id` может быть -1 для выбросов (не belonging to any cluster)
- Координаты должны быть в той же системе, что и оси проекций l₁, l₂, ...
- Если кластеризация не выполнена, `cluster_id` может быть 0 для всех точек (все точки одной области)

---

## 4. Формат нормалей (normals.csv) - ОПЦИОНАЛЬНО

**Формат**: CSV с разделителем-запятой, кодировка UTF-8

**Структура**:

| Column | Type | Description | Required |
|--------|------|-------------|----------|
| point_id | integer | Идентификатор точки (соответствует id в points.csv) | Да |
| nx | float | X-компонента нормали (нормализованная) | Да |
| ny | float | Y-компонента нормали | Да |
| nz | float | Z-компонента нормали | Да |
| ... | ... | ... (n_dimensions компонент) | Да |
| confidence | float | Уверенность в нормали (0-1, опционально) | Нет |

**Пример** (n_dimensions=3):

```csv
point_id,nx,ny,nz,confidence
0,0.1,0.9,0.4,0.95
1,0.2,0.8,0.5,0.93
2,-0.7,0.6,0.3,0.88
3,-0.6,0.7,0.3,0.90
4,0.5,0.8,0.2,0.85
```

**Примечания**:
- Нормали должны быть нормализованы (длина = 1.0)
- Направление: обычно "внутрь" области Θᵢ (от границы внутрь)
- Если файл не предоставлен, нормали будут вычислены автоматически (см. config.step2.normal_computation_method) или использован альтернативный функционал

---

## 5. Формат зон погрешности (tolerance_zones.csv) - ОПЦИОНАЛЬНО

**Формат**: CSV с разделителем-запятой, кодировка UTF-8

**Структура**:

| Column | Type | Description | Required |
|--------|------|-------------|----------|
| boundary_id | integer | Идентификатор границы (i, j) | Да |
| i | integer | Индекс первой области Θᵢ | Да |
| j | integer | Индекс второй области Θⱼ | Да |
| radius | float | Радиус шара погрешности rᵢⱼ (евклидово расстояние) | Да |
| center_x1 | float | Координата x₁ центра Δᵢⱼ (опционально) | Нет |
| center_x2 | float | Координата x₂ центра Δᵢⱼ (опционально) | Нет |
| ... | ... | ... (n_dimensions координат) | Нет |

**Пример** (n_dimensions=3):

```csv
boundary_id,i,j,radius,center_x1,center_x2,center_x3
0,0,1,0.15,2.8,3.0,1.2
1,1,2,0.12,4.2,2.4,1.8
2,0,2,0.18,2.5,3.8,1.5
```

**Примечания**:
- Если центр не задан, предполагается, что центр Δᵢⱼ - это среднее контрольных точек на границе Υᵢⱼ
- Радиус rᵢⱼ = min||Υᵢⱼ - ∂Δᵢⱼ|| (минимальное расстояние от границы до границы погрешности)
- Если файл не предоставлен, погрешность будет вычислена автоматически (например, как 5% от диапазона данных)

---

## 6. Формат метаданных (metadata.json) - ОПЦИОНАЛЬНО

**Формат**: JSON

**Структура**:

```json
{
  "description": "Название набора данных",
  "source": "Источник данных (например, UCI repository)",
  "n_dimensions": 5,
  "n_points": 1000,
  "n_clusters": 10,
  "coordinate_system": {
    "axis_names": ["x1", "x2", "x3", "x4", "x5"],
    "units": ["mm", "mm", "°C", "Pa", "s"]
  },
  "clustering": {
    "method": "dbscan",
    "parameters": {
      "eps": 0.5,
      "min_samples": 10
    }
  },
  "tolerance": {
    "method": "bootstrap",
    "confidence": 0.95
  },
  "normal_computation": {
    "method": "gradient",  // expert|gradient|heuristic
    "initial_approximation": "polynomial_degree_2"
  },
  "tags": ["synthetic", "test", "2D-projections"]
}
```

---

## 7. Полный пример набора входных данных

### 7.1. Структура директории

```
input_data/
├── config.yaml
├── points.csv
├── normals.csv
├── tolerance_zones.csv
└── metadata.json
```

### 7.2. Пример config.yaml

```yaml
pipeline:
  n_dimensions: 3
  random_seed: 12345
  checkpoint_dir: ./checkpoints
  resume: false
  error_policy: tolerant
  log_level: info

step1:
  clustering:
    method: dbscan
    eps: 0.3
    min_samples: 5
  axes:
    method: conditional_variance
    bins: 10
    validation: true
    validation_tolerance: 1e-6

step2:
  lambda: 1.0
  mu: 1.5
  max_attempts: 3
  auto_select_type: true
  max_degree: 4
  max_rbf_centers: 30
  tolerance: 1e-3
  approximation_types:
    - POLY_RBF
    - BSPLINE

step3:
  remove_parallel: true
  merge_similar: true
  similarity_tolerance: 1.0e-4
  remove_sparse: true
  min_points: 3
  check_consistency: true
  consistency_tolerance: 1.0e-3

step4:
  strict_mode: false
  boundary_tolerance: 1.0e-6
  k_blurred: 0.1

k_blurred_check:
  enabled: true
  k_value: 0.1
  quick_identification: true
  fail_action: warn

input_files:
  points: input_data/points.csv
  normals: input_data/normals.csv
  tolerance_zones: input_data/tolerance_zones.csv
  metadata: input_data/metadata.json

output_files:
  graph: output/final_graph.bin
  identification_api: output/identification_api.bin
  report: output/report.txt
  statistics: output/stats.csv
```

### 7.3. Пример points.csv (3D, 2 кластера)

```csv
id,x1,x2,x3,cluster_id,weight
0,1.2,3.4,0.8,0,1.0
1,1.5,3.6,0.9,0,1.0
2,1.3,3.5,0.7,0,1.0
3,1.4,3.3,0.85,0,1.0
4,1.6,3.7,1.0,0,1.0
5,4.1,2.3,1.7,1,1.0
6,4.3,2.5,1.9,1,1.0
7,4.2,2.4,1.8,1,1.0
8,4.0,2.2,1.6,1,1.0
9,4.4,2.6,2.0,1,1.0
```

### 7.4. Пример normals.csv (3D)

```csv
point_id,nx,ny,nz,confidence
0,0.1,0.9,0.4,0.95
1,0.2,0.8,0.5,0.93
2,0.15,0.85,0.45,0.94
3,0.12,0.88,0.42,0.96
4,0.18,0.82,0.48,0.92
5,-0.7,0.6,0.3,0.88
6,-0.6,0.7,0.3,0.90
7,-0.65,0.65,0.35,0.89
8,-0.72,0.58,0.28,0.87
9,-0.68,0.62,0.32,0.86
```

### 7.5. Пример tolerance_zones.csv

```csv
boundary_id,i,j,radius
0,0,1,0.15
```

(Здесь только одна граница между кластерами 0 и 1 с радиусом погрешности 0.15)

### 7.6. Пример metadata.json

```json
{
  "description": "Синтетические 3D данные с двумя кластерами",
  "source": "synthetic_generator",
  "n_dimensions": 3,
  "n_points": 10,
  "n_clusters": 2,
  "coordinate_system": {
    "axis_names": ["x", "y", "z"],
    "units": ["mm", "mm", "mm"]
  },
  "clustering": {
    "method": "dbscan",
    "parameters": {
      "eps": 0.3,
      "min_samples": 5
    }
  },
  "tolerance": {
    "method": "fixed_radius",
    "value": 0.15
  },
  "normal_computation": {
    "method": "expert",
    "note": "Нормали заданы вручную, направлены внутрь кластеров"
  },
  "tags": ["synthetic", "test", "small"]
}
```

---

## 8. Валидация входных данных

### 8.1. Проверки при загрузке

Пайплайн должен выполнять следующие проверки:

1. **config.yaml**:
   - Все обязательные поля присутствуют
   - Типы данных корректны (int, float, string, bool)
   - Значения в допустимых диапазонах:
     - `n_dimensions >= 1`
     - `eps > 0`, `min_samples >= 1`
     - `lambda >= 0`, `mu >= 0`
     - `tolerance > 0`

2. **points.csv**:
   - Файл существует и читаем
   - Все обязательные колонки присутствуют
   - Количество строк >= `min_points` (из config.step3)
   - Все `id` уникальны
   - Все координаты - числа (не NaN, не inf)
   - `cluster_id` - целые числа

3. **normals.csv** (если есть):
   - Количество строк совпадает с points.csv
   - Все `point_id` существуют в points.csv
   - Нормали нормализованы: для каждой строки sqrt(nx²+ny²+...)=1.0 ± 1e-6
   - Все компоненты - числа

4. **tolerance_zones.csv** (если есть):
   - Для каждой пары (i,j) есть не более одной записи
   - `radius > 0`
   - Если заданы центры, их количество координат = n_dimensions

### 8.2. Алгоритм валидации

```python
def validate_input_data(config_path):
    # 1. Загрузить config.yaml
    config = yaml.safe_load(open(config_path))
    
    # 2. Проверить pipeline.n_dimensions
    n = config['pipeline']['n_dimensions']
    assert n >= 1 and n <= 20, "n_dimensions must be in [1, 20]"
    
    # 3. Проверить шаги
    assert config['step1']['clustering']['method'] in ['dbscan', 'kmeans', 'meanshift']
    assert config['step1']['axes']['method'] in ['variance', 'conditional_variance']
    assert config['step2']['lambda'] >= 0
    assert config['step2']['mu'] >= 0
    
    # 4. Загрузить points.csv
    points = pd.read_csv(config['input_files']['points'])
    assert 'id' in points.columns
    assert all([f'x{i+1}' in points.columns for i in range(n)])
    assert points['id'].is_unique
    
    # 5. Проверить normals.csv (если есть)
    if 'normals' in config['input_files']:
        normals = pd.read_csv(config['input_files']['normals'])
        assert len(normals) == len(points)
        # Проверить нормализацию
        for _, row in normals.iterrows():
            components = [row[f'n{i+1}'] for i in range(n)]
            norm = np.linalg.norm(components)
            assert abs(norm - 1.0) < 1e-6, f"Normal not normalized: {norm}"
    
    # 6. Проверить tolerance_zones.csv (если есть)
    if 'tolerance_zones' in config['input_files']:
        tol = pd.read_csv(config['input_files']['tolerance_zones'])
        assert 'i' in tol.columns and 'j' in tol.columns
        assert 'radius' in tol.columns
        assert (tol['radius'] > 0).all()
    
    return True
```

---

## 9. Программный интерфейс загрузки данных

### 9.1. Класс InputDataLoader (C++)

```cpp
struct InputConfig {
    int n_dimensions;
    int random_seed;
    std::string checkpoint_dir;
    bool resume;
    ErrorHandlingPolicy error_policy;
    LogLevel log_level;
    
    // Step1
    ClusteringConfig clustering;
    AxesConfig axes;
    
    // Step2
    float lambda;
    float mu;
    int max_attempts;
    bool auto_select_type;
    int max_degree;
    int max_rbf_centers;
    float tolerance;
    std::vector<ApproximationType> allowed_types;
    
    // Step3
    bool remove_parallel;
    bool merge_similar;
    float similarity_tolerance;
    bool remove_sparse;
    int min_points;
    bool check_consistency;
    float consistency_tolerance;
    
    // Step4
    bool strict_mode;
    float boundary_tolerance;
    float k_blurred;
    
    // K-blurred check
    bool k_blurred_enabled;
    float k_value;
    bool quick_identification;
    std::string fail_action;
    
    // Input files
    std::string points_path;
    std::string normals_path;  // может быть пустым
    std::string tolerance_zones_path;  // может быть пустым
    std::string metadata_path;  // может быть пустым
    
    // Output files
    std::string graph_output_path;
    std::string identification_api_output_path;
    std::string report_output_path;
    std::string statistics_output_path;
};

struct PointCloud {
    int n_points;
    int n_dimensions;
    Eigen::MatrixXd points;  // n_points × n_dimensions
    Eigen::VectorXi cluster_ids;  // n_points
    Eigen::VectorXd weights;  // n_points (опционально, по умолчанию 1.0)
};

struct NormalCloud {
    int n_points;
    int n_dimensions;
    Eigen::MatrixXd normals;  // n_points × n_dimensions (нормализованы)
    Eigen::VectorXd confidence;  // n_points (опционально)
};

struct ToleranceZone {
    int boundary_i;
    int boundary_j;
    double radius;
    Eigen::VectorXd center;  // n_dimensions (опционально)
};

class InputDataLoader {
public:
    explicit InputDataLoader(const std::string& config_path);
    
    // Загрузить и валидировать все данные
    void load();
    
    // Геттеры
    const InputConfig& config() const { return config_; }
    const PointCloud& points() const { return points_; }
    const NormalCloud& normals() const { return normals_; }
    const std::vector<ToleranceZone>& tolerance_zones() const { return tolerance_zones_; }
    const nlohmann::json& metadata() const { return metadata_; }
    
    // Проверить, загружены ли нормали
    bool has_normals() const { return normals_.n_points > 0; }
    
    // Проверить, загружены ли зоны погрешности
    bool has_tolerance_zones() const { return !tolerance_zones_.empty(); }
    
private:
    InputConfig config_;
    PointCloud points_;
    NormalCloud normals_;
    std::vector<ToleranceZone> tolerance_zones_;
    nlohmann::json metadata_;
    
    void loadConfig(const std::string& path);
    void loadPoints();
    void loadNormals();
    void loadToleranceZones();
    void loadMetadata();
    void validate() const;
};
```

### 9.2. Использование

```cpp
int main() {
    try {
        // Загрузка входных данных
        InputDataLoader loader("config.yaml");
        loader.load();
        
        const auto& config = loader.config();
        const auto& points = loader.points();
        const auto& normals = loader.normals();
        const auto& tolerance_zones = loader.tolerance_zones();
        
        std::cout << "Loaded " << points.n_points << " points, "
                  << points.n_dimensions << " dimensions\n";
        
        if (loader.has_normals()) {
            std::cout << "Normals provided\n";
        } else {
            std::cout << "Normals will be computed automatically\n";
        }
        
        // Запуск пайплайна
        MixedApproximationPipeline pipeline(config);
        BoundaryGraph graph = pipeline.build(points, normals, tolerance_zones);
        
        // Сохранение результатов
        pipeline.save_graph(graph, config.graph_output_path);
        
        std::cout << "Pipeline completed successfully\n";
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}
```

---

## 10. Пример генерации синтетических данных

Для тестирования пайплайна полезен генератор синтетических данных:

```python
import numpy as np
import pandas as pd
import json

def generate_synthetic_data(
    n_points=1000,
    n_clusters=5,
    n_dimensions=3,
    cluster_std=0.5,
    random_state=42
):
    """Генерация синтетических данных с кластерами"""
    np.random.seed(random_state)
    
    # Центры кластеров
    centers = np.random.uniform(-10, 10, size=(n_clusters, n_dimensions))
    
    # Генерация точек
    points = []
    cluster_ids = []
    
    for i in range(n_clusters):
        n_points_i = n_points // n_clusters
        cluster_points = np.random.normal(
            centers[i], cluster_std, size=(n_points_i, n_dimensions)
        )
        points.append(cluster_points)
        cluster_ids.extend([i] * n_points_i)
    
    points = np.vstack(points)
    
    # Создание DataFrame
    df = pd.DataFrame(
        points,
        columns=[f'x{i+1}' for i in range(n_dimensions)]
    )
    df.insert(0, 'id', range(len(df)))
    df['cluster_id'] = cluster_ids
    df['weight'] = 1.0
    
    return df

def generate_normals(points_df, cluster_ids):
    """Генерация нормалей (упрощённо: от центроида к точке)"""
    n_dimensions = len([c for c in points_df.columns if c.startswith('x')])
    normals = []
    
    for idx, row in points_df.iterrows():
        cluster = row['cluster_id']
        centroid = points_df[points_df['cluster_id'] == cluster].mean()
        
        point = np.array([row[f'x{i+1}'] for i in range(n_dimensions)])
        cent = np.array([centroid[f'x{i+1}'] for i in range(n_dimensions)])
        
        normal = point - cent
        normal = normal / np.linalg.norm(normal)
        
        normals.append(normal)
    
    normals_df = pd.DataFrame(
        normals,
        columns=[f'n{i+1}' for i in range(n_dimensions)]
    )
    normals_df.insert(0, 'point_id', points_df['id'])
    normals_df['confidence'] = 0.9
    
    return normals_df

# Генерация
points = generate_synthetic_data(n_points=500, n_clusters=4, n_dimensions=3)
normals = generate_normals(points, points['cluster_id'])

# Сохранение
points.to_csv('input_data/points.csv', index=False)
normals.to_csv('input_data/normals.csv', index=False)

# Генерация tolerance_zones (упрощённо: одинаковый радиус для всех границ)
unique_clusters = sorted(points['cluster_id'].unique())
tolerance_data = []
for i in range(len(unique_clusters)):
    for j in range(i+1, len(unique_clusters)):
        tolerance_data.append({
            'boundary_id': len(tolerance_data),
            'i': unique_clusters[i],
            'j': unique_clusters[j],
            'radius': 0.1
        })
tolerance_df = pd.DataFrame(tolerance_data)
tolerance_df.to_csv('input_data/tolerance_zones.csv', index=False)

# Генерация metadata
metadata = {
    "description": "Synthetic 3D clusters for testing",
    "source": "generator",
    "n_dimensions": 3,
    "n_points": len(points),
    "n_clusters": len(unique_clusters),
    "coordinate_system": {
        "axis_names": ["x", "y", "z"],
        "units": ["mm", "mm", "mm"]
    },
    "clustering": {
        "method": "synthetic",
        "parameters": {
            "n_clusters": len(unique_clusters),
            "cluster_std": 0.5
        }
    },
    "tolerance": {
        "method": "fixed_radius",
        "value": 0.1
    },
    "normal_computation": {
        "method": "centroid"
    },
    "tags": ["synthetic", "test"]
}
with open('input_data/metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
```

---

## 11. Рекомендации по использованию

### 11.1. Подготовка реальных данных

1. **Кластеризация**: выполнить DBSCAN/K-means на исходных данных, получить `cluster_id` для каждой точки
2. **Нормали**: 
   - Если известны (например, из физических соображений) - задать вручную
   - Если нет - использовать вычислительный метод (градиент начальной аппроксимации) или оставить пустым (будет использован альтернативный функционал)
3. **Погрешность**: оценить экспериментально (бутстреп, кросс-валидация) или задать консервативно (5-10% от диапазона)

### 11.2. Автоматическая конвертация

Для удобства можно создать утилиту `convert_input.py`, преобразующую данные из других форматов:

```python
#!/usr/bin/env python3
"""
Конвертация входных данных в требуемый формат.
Поддерживаемые источники:
- CSV с произвольными именами колонок
- ARFF (Weka)
- MAT (MATLAB)
- NPY (NumPy)
"""

import argparse
import pandas as pd
import numpy as np
import json

def convert_csv(input_path, output_dir, config):
    """Конвертация CSV"""
    df = pd.read_csv(input_path)
    
    # Маппинг колонок
    coord_cols = config.get('coordinate_columns', ['x1', 'x2', 'x3'])
    cluster_col = config.get('cluster_column', 'cluster_id')
    
    # Переименовать
    df = df.rename(columns={
        cluster_col: 'cluster_id'
    })
    
    # Сохранить
    df.to_csv(f'{output_dir}/points.csv', index=False)
    
    # Создать config.yaml
    # ...

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input', help='Input file path')
    parser.add_argument('output_dir', help='Output directory')
    parser.add_argument('--format', default='csv', choices=['csv', 'arff', 'mat', 'npy'])
    parser.add_argument('--config', help='Configuration JSON for column mapping')
    args = parser.parse_args()
    
    # Конвертация
    # ...
```

---

## 12. Заключение

Предложенный формат входных данных:

1. **Гибкий**: поддерживает обязательные и опциональные данные
2. **Валидируемый**: чёткие правила проверки целостности
3. **Практичный**: использует распространённые форматы (YAML, CSV)
4. **Расширяемый**: можно добавлять новые параметры без нарушения обратной совместимости
5. **Документированный**: примеры и генератор синтетических данных

**Файлы deliverables**:
- `input_data_format.md` (этот документ) - полное описание формата
- `config.example.yaml` - пример конфигурационного файла
- `points.example.csv` - пример контрольных точек
- `normals.example.csv` - пример нормалей
- `tolerance_zones.example.csv` - пример зон погрешности
- `metadata.example.json` - пример метаданных
- `generate_synthetic_data.py` - генератор синтетических данных
- `validate_input.py` - валидатор входных данных

Формат готов к реализации в режиме Code.