# План реализации подготовительного шага: Чтение входных данных на C++

## 1. Обзор

**Цель**: Реализовать модуль загрузки и валидации входных данных для пайплайна смешанной аппроксимации границ.

**Входные данные**:
- `config.yaml` - конфигурационный файл (YAML)
- `points.csv` - контрольные точки (CSV)
- `normals.csv` - нормали (CSV, опционально)
- `tolerance_zones.csv` - зоны погрешности (CSV, опционально)
- `metadata.json` - метаданные (JSON, опционально)

**Выход**: Структурированные данные в памяти, готовые для передачи в Шаг 1 (Инициализация).

**Зависимости**:
- Язык: C++17/20
- Библиотеки: yaml-cpp, nlohmann/json, Eigen, spdlog (опционально)
- Система сборки: CMake 3.18+

---

## 2. Архитектура модуля

### 2.1. Структура проекта

```
src/
├── data_loading/
│   ├── CMakeLists.txt
│   ├── input_data_loader.hpp
│   ├── input_data_loader.cpp
│   ├── config_parser.hpp
│   ├── config_parser.cpp
│   ├── csv_parser.hpp
│   ├── csv_parser.cpp
│   ├── json_parser.hpp
│   ├── json_parser.cpp
│   ├── data_validator.hpp
│   ├── data_validator.cpp
│   └── error_handler.hpp
├── utils/
│   ├── logger.hpp
│   └── logger.cpp
└── main.cpp
```

### 2.2. Ключевые структуры данных

На основе `plans/input_data_format.md` и `plans/interface_specification.md`:

```cpp
// Тип политики обработки ошибок
enum class ErrorHandlingPolicy {
    STRICT,       // бросать исключение при любой ошибке
    TOLERANT,     // логировать, пропускать, продолжать
    SKIP_INVALID  // пропускать некорректные данные
};

// Уровни логирования
enum class LogLevel {
    DEBUG,
    INFO,
    WARN,
    ERROR
};

// Конфигурация пайплайна (полная структура из YAML)
struct PipelineConfig {
    // Общие параметры
    int n_dimensions;
    int random_seed;
    std::string checkpoint_dir;
    bool resume;
    ErrorHandlingPolicy error_policy;
    LogLevel log_level;

    // Step1: Инициализация
    struct {
        std::string clustering_method;  // "dbscan", "kmeans", "meanshift"
        float dbscan_eps;
        int dbscan_min_samples;
        int kmeans_k;
        float meanshift_bandwidth;
        std::string axes_method;  // "variance", "conditional_variance"
        int axes_bins;
        bool axes_validation;
        float axes_validation_tolerance;
    } step1;

    // Step2: Аппроксимация
    struct {
        float lambda;
        float mu;
        int max_attempts;
        bool auto_select_type;
        int max_degree;
        int max_rbf_centers;
        float tolerance;
        std::vector<std::string> approximation_types;
    } step2;

    // Step3: Пост-обработка
    struct {
        bool remove_parallel;
        bool merge_similar;
        float similarity_tolerance;
        bool remove_sparse;
        int min_points;
        bool check_consistency;
        float consistency_tolerance;
    } step3;

    // Step4: Идентификация
    struct {
        bool strict_mode;
        float boundary_tolerance;
        float k_blurred;
    } step4;

    // K-blurred check
    struct {
        bool enabled;
        float k_value;
        bool quick_identification;
        std::string fail_action;
    } k_blurred_check;

    // Пути к файлам
    struct {
        std::string points;
        std::string normals;           // может быть пустым
        std::string tolerance_zones;   // может быть пустым
        std::string metadata;          // может быть пустым
    } input_files;

    // Выходные файлы
    struct {
        std::string graph;
        std::string identification_api;
        std::string report;      // опционально
        std::string statistics;  // опционально
    } output_files;
};

// Контрольная точка
struct Point {
    int id;
    Eigen::VectorXd coordinates;  // размер: n_dimensions
    int cluster_id;
    double weight;
};

// Облако точек
struct PointCloud {
    int n_points;
    int n_dimensions;
    std::vector<Point> points;

    // Быстрый доступ по индексу
    Eigen::MatrixXd coordinates_matrix() const;  // n_points × n_dimensions
    Eigen::VectorXi cluster_ids() const;         // n_points
    Eigen::VectorXd weights() const;             // n_points

    // Поиск по ID
    std::unordered_map<int, int> id_to_index;  // point_id -> индекс в points
};

// Облако нормалей
struct NormalCloud {
    int n_points;
    int n_dimensions;
    std::vector<Eigen::VectorXd> normals;  // нормализованы
    std::vector<double> confidence;        // опционально

    // Быстрый доступ по индексу точки
    Eigen::MatrixXd normals_matrix() const;  // n_points × n_dimensions
};

// Зона погрешности
struct ToleranceZone {
    int boundary_id;
    int i;  // индекс области Θᵢ
    int j;  // индекс области Θⱼ
    double radius;
    std::optional<Eigen::VectorXd> center;  // размер: n_dimensions, опционально
};

// Метаданные
struct Metadata {
    std::string description;
    std::string source;
    int n_dimensions;
    int n_points;
    int n_clusters;
    std::vector<std::string> axis_names;
    std::vector<std::string> units;
    nlohmann::json raw;  // полный JSON для совместимости
};

// Результат загрузки всех данных
struct LoadedData {
    PipelineConfig config;
    PointCloud points;
    std::optional<NormalCloud> normals;  // может отсутствовать
    std::vector<ToleranceZone> tolerance_zones;  // может быть пустым
    std::optional<Metadata> metadata;   // может отсутствовать

    // Статистика загрузки
    struct {
        double config_load_time_ms;
        double points_load_time_ms;
        double normals_load_time_ms;
        double tolerance_zones_load_time_ms;
        double metadata_load_time_ms;
        double validation_time_ms;
        double total_time_ms;
    } timing;
};
```

---

## 3. Детальный план реализации

### 3.1. Подготовка окружения и зависимостей

**Задача 1.1**: Настроить CMake проект

```cmake
cmake_minimum_required(VERSION 3.18)
project(MixedApproximationDataLoader)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Поиск Eigen3
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# yaml-cpp
find_package(yaml-cpp REQUIRED)

# nlohmann_json (header-only)
find_package(nlohmann_json 3.2.0 REQUIRED)

# spdlog (логирование, опционально)
find_package(spdlog QUIET)
if(NOT spdlog_FOUND)
    option(USE_SPDLOG "Use spdlog for logging" OFF)
endif()

# Добавление исполняемого файла
add_executable(load_data
    src/main.cpp
    src/data_loading/input_data_loader.cpp
    src/data_loading/config_parser.cpp
    src/data_loading/csv_parser.cpp
    src/data_loading/json_parser.cpp
    src/data_loading/data_validator.cpp
)

target_include_directories(load_data PRIVATE
    ${EIGEN3_INCLUDE_DIR}
    ${YAML_CPP_INCLUDE_DIR}
    ${NLHMANN_JSON_INCLUDE_DIR}
    src
)

target_link_libraries(load_data PRIVATE
    Eigen3::Eigen
    yaml-cpp
    nlohmann_json::nlohmann_json
)

if(spdlog_FOUND)
    target_link_libraries(load_data PRIVATE spdlog::spdlog)
    target_compile_definitions(load_data PRIVATE USE_SPDLOG)
endif()
```

**Задача 1.2**: Создать заголовочные файлы с определениями структур

Файлы:
- `input_data_loader.hpp` - основной интерфейс загрузчика
- `config_parser.hpp` - парсер YAML конфигурации
- `csv_parser.hpp` - парсер CSV файлов
- `json_parser.hpp` - парсер JSON метаданных
- `data_validator.hpp` - валидация данных
- `error_handler.hpp` - обработка ошибок

---

### 3.2. Реализация парсера YAML конфигурации

**Задача 2.1**: Реализовать `ConfigParser` класс

```cpp
// config_parser.hpp
class ConfigParser {
public:
    explicit ConfigParser(const std::string& config_path);
    explicit ConfigParser(const YAML::Node& root_node);

    PipelineConfig parse() const;

private:
    std::string config_path_;
    YAML::Node root_node_;

    void load_yaml();
    PipelineConfig create_config() const;
    void parse_pipeline_section(PipelineConfig& config) const;
    void parse_step1_section(PipelineConfig& config) const;
    void parse_step2_section(PipelineConfig& config) const;
    void parse_step3_section(PipelineConfig& config) const;
    void parse_step4_section(PipelineConfig& config) const;
    void parse_k_blurred_section(PipelineConfig& config) const;
    void parse_input_files_section(PipelineConfig& config) const;
    void parse_output_files_section(PipelineConfig& config) const;

    ErrorHandlingPolicy string_to_error_policy(const std::string& s) const;
    LogLevel string_to_log_level(const std::string& s) const;
    std::vector<std::string> parse_string_list(const YAML::Node& node) const;
};
```

**Задача 2.2**: Реализовать валидацию конфигурации

```cpp
// В методе parse() после создания config:
void validate_config(const PipelineConfig& config) const;

// Проверки:
// - n_dimensions >= 1 && n_dimensions <= 20
// - random_seed >= 0
// - step1.clustering_method в {"dbscan", "kmeans", "meanshift"}
// - step1.axes_method в {"variance", "conditional_variance"}
// - step1.axes_bins >= 1
// - step1.dbscan_eps > 0
// - step1.dbscan_min_samples >= 1
// - step1.kmeans_k >= 1
// - step1.meanshift_bandwidth > 0
// - step2.lambda >= 0
// - step2.mu >= 0
// - step2.max_attempts >= 1
// - step2.max_degree >= 1
// - step2.max_rbf_centers >= 1
// - step2.tolerance > 0
// - step3.min_points >= 1
// - step3.similarity_tolerance > 0
// - step3.consistency_tolerance > 0
// - step4.boundary_tolerance > 0
// - step4.k_blurred > 0
// - k_blurred_check.k_value > 0
// - input_files.points не пустой
// - Все пути к файлам корректные (относительно config.yaml)
```

**Задача 2.3**: Обработка ошибок

- При отсутствии обязательных полей: бросать `YAML::Exception` или `std::invalid_argument`
- При неверных значениях: бросать `std::invalid_argument` с описанием
- При ошибках чтения файла: бросать `std::runtime_error`

---

### 3.3. Реализация парсера CSV

**Задача 3.1**: Создать общий CSV парсер

```cpp
// csv_parser.hpp
class CsvParser {
public:
    struct Options {
        char delimiter = ',';
        bool has_header = true;
        std::string comment_char = "#";
        bool trim_whitespace = true;
    };

    CsvParser(const std::string& file_path, Options options = {});

    // Чтение всего файла в память
    std::vector<std::vector<std::string>> read_all();

    // Чтение с автоматическим преобразованием типов
    template<typename T>
    std::vector<T> read_column(const std::string& column_name);

    // Проверка существования колонки
    bool has_column(const std::string& column_name) const;

    // Получение списка колонок
    std::vector<std::string> column_names() const;

    // Получение числа строк
    size_t row_count() const;

private:
    std::string file_path_;
    Options options_;
    std::vector<std::string> header_;
    std::vector<std::vector<std::string>> data_;

    void load_file();
    std::vector<std::string> parse_line(const std::string& line) const;
    std::string trim(const std::string& s) const;
    template<typename T>
    T convert_string(const std::string& s) const;
};
```

**Задача 3.2**: Специализированные методы для загрузки points

```cpp
// input_data_loader.cpp
PointCloud load_points(const PipelineConfig& config) {
    auto start = timer.now();

    CsvParser parser(config.input_files.points);
    auto data = parser.read_all();
    auto columns = parser.column_names();

    // Проверка обязательных колонок
    std::vector<std::string> required = {"id", "cluster_id"};
    for (int i = 0; i < config.n_dimensions; ++i) {
        required.push_back("x" + std::to_string(i + 1));
    }
    for (const auto& col : required) {
        if (!parser.has_column(col)) {
            throw DataFormatError("Missing required column: " + col);
        }
    }

    // Чтение данных
    PointCloud cloud;
    cloud.n_dimensions = config.n_dimensions;
    cloud.n_points = data.size();

    // Маппинг колонок
    int id_idx = parser.column_index("id");
    int cluster_id_idx = parser.column_index("cluster_id");
    std::vector<int> coord_indices;
    for (int i = 0; i < config.n_dimensions; ++i) {
        coord_indices.push_back(parser.column_index("x" + std::to_string(i + 1)));
    }
    int weight_idx = parser.has_column("weight") ? parser.column_index("weight") : -1;

    // Заполнение точек
    cloud.points.reserve(cloud.n_points);
    cloud.id_to_index.reserve(cloud.n_points);

    for (size_t row = 0; row < data.size(); ++row) {
        Point point;
        point.id = parser.convert_string<int>(data[row][id_idx]);
        point.coordinates = Eigen::VectorXd(config.n_dimensions);
        for (int d = 0; d < config.n_dimensions; ++d) {
            point.coordinates[d] = parser.convert_string<double>(
                data[row][coord_indices[d]]
            );
        }
        point.cluster_id = parser.convert_string<int>(data[row][cluster_id_idx]);
        point.weight = weight_idx >= 0 ?
            parser.convert_string<double>(data[row][weight_idx]) : 1.0;

        // Проверка уникальности ID
        if (cloud.id_to_index.find(point.id) != cloud.id_to_index.end()) {
            throw DataFormatError("Duplicate point id: " + std::to_string(point.id));
        }
        cloud.id_to_index[point.id] = cloud.points.size();
        cloud.points.push_back(std::move(point));
    }

    timing.points_load_time_ms = timer.elapsed_ms();
    return cloud;
}
```

**Задача 3.3**: Загрузка normals

```cpp
std::optional<NormalCloud> load_normals(
    const PipelineConfig& config,
    const PointCloud& points
) {
    if (config.input_files.normals.empty()) {
        return std::nullopt;
    }

    auto start = timer.now();

    CsvParser parser(config.input_files.normals);
    auto data = parser.read_all();

    // Проверка колонок
    std::vector<std::string> required = {"point_id"};
    for (int i = 0; i < config.n_dimensions; ++i) {
        required.push_back("n" + std::to_string(i + 1));
    }
    for (const auto& col : required) {
        if (!parser.has_column(col)) {
            throw DataFormatError("Missing required column in normals: " + col);
        }
    }

    NormalCloud cloud;
    cloud.n_dimensions = config.n_dimensions;
    cloud.n_points = data.size();

    int point_id_idx = parser.column_index("point_id");
    std::vector<int> normal_indices;
    for (int i = 0; i < config.n_dimensions; ++i) {
        normal_indices.push_back(parser.column_index("n" + std::to_string(i + 1)));
    }
    int confidence_idx = parser.has_column("confidence") ?
        parser.column_index("confidence") : -1;

    cloud.normals.reserve(cloud.n_points);
    cloud.confidence.reserve(cloud.n_points);

    for (size_t row = 0; row < data.size(); ++row) {
        int point_id = parser.convert_string<int>(data[row][point_id_idx]);

        // Проверка, что точка существует
        if (points.id_to_index.find(point_id) == points.id_to_index.end()) {
            throw DataFormatError("Normal references non-existent point id: " +
                                  std::to_string(point_id));
        }

        Eigen::VectorXd normal(config.n_dimensions);
        for (int d = 0; d < config.n_dimensions; ++d) {
            normal[d] = parser.convert_string<double>(
                data[row][normal_indices[d]]
            );
        }

        // Проверка нормализации
        double norm = normal.norm();
        if (std::abs(norm - 1.0) > 1e-6) {
            if (config.error_policy == ErrorHandlingPolicy::STRICT) {
                throw DataFormatError("Normal not normalized: point_id=" +
                                      std::to_string(point_id) + ", norm=" +
                                      std::to_string(norm));
            } else {
                // Нормализовать автоматически (tolerant режим)
                normal /= norm;
            }
        }

        cloud.normals.push_back(std::move(normal));

        if (confidence_idx >= 0) {
            cloud.confidence.push_back(parser.convert_string<double>(
                data[row][confidence_idx]
            ));
        } else {
            cloud.confidence.push_back(1.0);
        }
    }

    timing.normals_load_time_ms = timer.elapsed_ms();
    return cloud;
}
```

**Задача 3.4**: Загрузка tolerance_zones

```cpp
std::vector<ToleranceZone> load_tolerance_zones(
    const PipelineConfig& config,
    const PointCloud& points
) {
    if (config.input_files.tolerance_zones.empty()) {
        return {};
    }

    auto start = timer.now();

    CsvParser parser(config.input_files.tolerance_zones);
    auto data = parser.read_all();

    // Проверка колонок
    std::vector<std::string> required = {
        "boundary_id", "i", "j", "radius"
    };
    for (const auto& col : required) {
        if (!parser.has_column(col)) {
            throw DataFormatError("Missing required column in tolerance_zones: " + col);
        }
    }

    std::vector<ToleranceZone> zones;
    zones.reserve(data.size());

    int boundary_id_idx = parser.column_index("boundary_id");
    int i_idx = parser.column_index("i");
    int j_idx = parser.column_index("j");
    int radius_idx = parser.column_index("radius");

    // Проверка наличия колонок центра
    bool has_center = true;
    std::vector<int> center_indices;
    for (int d = 0; d < config.n_dimensions; ++d) {
        std::string col = "center_x" + std::to_string(d + 1);
        if (!parser.has_column(col)) {
            has_center = false;
            break;
        }
        center_indices.push_back(parser.column_index(col));
    }

    for (size_t row = 0; row < data.size(); ++row) {
        ToleranceZone zone;
        zone.boundary_id = parser.convert_string<int>(data[row][boundary_id_idx]);
        zone.i = parser.convert_string<int>(data[row][i_idx]);
        zone.j = parser.convert_string<int>(data[row][j_idx]);
        zone.radius = parser.convert_string<double>(data[row][radius_idx]);

        if (zone.radius <= 0) {
            throw DataFormatError("Invalid radius: " + std::to_string(zone.radius));
        }

        if (has_center) {
            Eigen::VectorXd center(config.n_dimensions);
            for (int d = 0; d < config.n_dimensions; ++d) {
                center[d] = parser.convert_string<double>(
                    data[row][center_indices[d]]
                );
            }
            zone.center = center;
        } else {
            zone.center = std::nullopt;
        }

        zones.push_back(std::move(zone));
    }

    timing.tolerance_zones_load_time_ms = timer.elapsed_ms();
    return zones;
}
```

**Задача 3.5**: Загрузка metadata

```cpp
std::optional<Metadata> load_metadata(
    const PipelineConfig& config,
    const PointCloud& points
) {
    if (config.input_files.metadata.empty()) {
        return std::nullopt;
    }

    auto start = timer.now();

    std::ifstream file(config.input_files.metadata);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open metadata file: " + config.input_files.metadata);
    }

    nlohmann::json json;
    try {
        file >> json;
    } catch (const nlohmann::json::parse_error& e) {
        throw DataFormatError("JSON parse error in metadata: " + std::string(e.what()));
    }

    Metadata metadata;
    metadata.description = json.value("description", "");
    metadata.source = json.value("source", "");
    metadata.n_dimensions = json.value("n_dimensions", config.n_dimensions);
    metadata.n_points = json.value("n_points", static_cast<int>(points.n_points));
    metadata.n_clusters = json.value("n_clusters", 0);
    metadata.raw = std::move(json);

    // Извлечение axis_names и units, если есть
    if (json.contains("coordinate_system")) {
        auto& cs = json["coordinate_system"];
        if (cs.contains("axis_names")) {
            metadata.axis_names = cs["axis_names"].get<std::vector<std::string>>();
        }
        if (cs.contains("units")) {
            metadata.units = cs["units"].get<std::vector<std::string>>();
        }
    }

    timing.metadata_load_time_ms = timer.elapsed_ms();
    return metadata;
}
```

---

### 3.4. Система валидации данных

**Задача 4.1**: Создать `DataValidator` класс

```cpp
// data_validator.hpp
class DataValidator {
public:
    enum class ValidationResult {
        VALID,
        WARNING,
        ERROR
    };

    struct ValidationIssue {
        ValidationResult severity;
        std::string message;
        std::string details;
    };

    static std::vector<ValidationIssue> validate_all(
        const PipelineConfig& config,
        const PointCloud& points,
        const std::optional<NormalCloud>& normals,
        const std::vector<ToleranceZone>& tolerance_zones
    );

private:
    static std::vector<ValidationIssue> validate_config(const PipelineConfig& config);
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
    static std::vector<ValidationIssue> validate_cross_references(
        const PointCloud& points,
        const std::optional<NormalCloud>& normals
    );
};
```

**Задача 4.2**: Реализовать проверки для points

```cpp
std::vector<DataValidator::ValidationIssue> DataValidator::validate_points(
    const PipelineConfig& config,
    const PointCloud& points
) {
    std::vector<ValidationIssue> issues;

    // Проверка количества точек
    if (points.n_points < config.step3.min_points) {
        issues.push_back({
            ValidationResult::ERROR,
            "Insufficient points",
            "Required: " + std::to_string(config.step3.min_points) +
            ", got: " + std::to_string(points.n_points)
        });
    }

    // Проверка размерности
    if (points.n_dimensions != config.n_dimensions) {
        issues.push_back({
            ValidationResult::ERROR,
            "Dimension mismatch",
            "Config expects " + std::to_string(config.n_dimensions) +
            " dimensions, points have " + std::to_string(points.n_dimensions)
        });
    }

    // Проверка координат на NaN/Inf
    for (const auto& point : points.points) {
        for (int d = 0; d < point.coordinates.size(); ++d) {
            double val = point.coordinates[d];
            if (std::isnan(val) || std::isinf(val)) {
                issues.push_back({
                    ValidationResult::ERROR,
                    "Invalid coordinate value",
                    "Point id=" + std::to_string(point.id) +
                    ", dimension=" + std::to_string(d) +
                    ", value=" + std::to_string(val)
                });
            }
        }
    }

    // Проверка уникальности ID (уже делается при загрузке)
    // Проверка cluster_id на корректность
    std::unordered_set<int> cluster_ids;
    for (const auto& point : points.points) {
        cluster_ids.insert(point.cluster_id);
    }
    // cluster_id может быть -1 для выбросов

    // Проверка весов
    for (const auto& point : points.points) {
        if (point.weight <= 0) {
            issues.push_back({
                ValidationResult::WARNING,
                "Invalid point weight",
                "Point id=" + std::to_string(point.id) +
                ", weight=" + std::to_string(point.weight)
            });
        }
    }

    // Проверка, что все кластеры имеют хотя бы min_points точек
    std::unordered_map<int, int> cluster_counts;
    for (const auto& point : points.points) {
        if (point.cluster_id >= 0) {  // не выброс
            cluster_counts[point.cluster_id]++;
        }
    }
    for (const auto& [cluster_id, count] : cluster_counts) {
        if (count < config.step3.min_points) {
            issues.push_back({
                ValidationResult::WARNING,
                "Cluster has too few points",
                "Cluster " + std::to_string(cluster_id) +
                " has " + std::to_string(count) +
                " points (min required: " + std::to_string(config.step3.min_points) + ")"
            });
        }
    }

    return issues;
}
```

**Задача 4.3**: Валидация нормалей

```cpp
std::vector<DataValidator::ValidationIssue> DataValidator::validate_normals(
    const PipelineConfig& config,
    const PointCloud& points,
    const NormalCloud& normals
) {
    std::vector<ValidationIssue> issues;

    // Проверка соответствия количества
    if (normals.n_points != points.n_points) {
        issues.push_back({
            ValidationResult::ERROR,
            "Normals count mismatch",
            "Points: " + std::to_string(points.n_points) +
            ", normals: " + std::to_string(normals.n_points)
        });
        return issues;  // Дальнейшие проверки бессмысленны
    }

    // Проверка размерности
    if (normals.n_dimensions != config.n_dimensions) {
        issues.push_back({
            ValidationResult::ERROR,
            "Normals dimension mismatch",
            "Config expects " + std::to_string(config.n_dimensions) +
            " dimensions, normals have " + std::to_string(normals.n_dimensions)
        });
    }

    // Проверка нормализации и NaN/Inf
    for (size_t i = 0; i < normals.normals.size(); ++i) {
        const auto& normal = normals.normals[i];

        // Проверка на NaN/Inf
        for (int d = 0; d < normal.size(); ++d) {
            if (std::isnan(normal[d]) || std::isinf(normal[d])) {
                issues.push_back({
                    ValidationResult::ERROR,
                    "Invalid normal component",
                    "Normal index=" + std::to_string(i) +
                    ", dimension=" + std::to_string(d)
                });
            }
        }

        // Проверка нормализации
        double norm = normal.norm();
        if (std::abs(norm - 1.0) > 1e-4) {
            issues.push_back({
                ValidationResult::WARNING,
                "Normal not normalized",
                "Normal index=" + std::to_string(i) +
                ", norm=" + std::to_string(norm)
            });
        }

        // Проверка уверенности
        if (normals.confidence[i] < 0 || normals.confidence[i] > 1) {
            issues.push_back({
                ValidationResult::WARNING,
                "Invalid confidence value",
                "Normal index=" + std::to_string(i) +
                ", confidence=" + std::to_string(normals.confidence[i])
            });
        }
    }

    return issues;
}
```

**Задача 4.4**: Валидация tolerance_zones

```cpp
std::vector<DataValidator::ValidationIssue> DataValidator::validate_tolerance_zones(
    const PipelineConfig& config,
    const PointCloud& points,
    const std::vector<ToleranceZone>& zones
) {
    std::vector<ValidationIssue> issues;

    if (zones.empty()) {
        return issues;
    }

    // Проверка уникальности boundary_id
    std::unordered_set<int> boundary_ids;
    for (const auto& zone : zones) {
        if (boundary_ids.count(zone.boundary_id)) {
            issues.push_back({
                ValidationResult::ERROR,
                "Duplicate boundary_id",
                "boundary_id=" + std::to_string(zone.boundary_id)
            });
        }
        boundary_ids.insert(zone.boundary_id);
    }

    // Проверка индексов кластеров
    std::unordered_set<int> cluster_ids;
    for (const auto& point : points.points) {
        if (point.cluster_id >= 0) {
            cluster_ids.insert(point.cluster_id);
        }
    }

    for (const auto& zone : zones) {
        if (cluster_ids.count(zone.i) == 0 && zone.i >= 0) {
            issues.push_back({
                ValidationResult::ERROR,
                "Invalid cluster index i",
                "boundary_id=" + std::to_string(zone.boundary_id) +
                ", i=" + std::to_string(zone.i) + " does not exist"
            });
        }
        if (cluster_ids.count(zone.j) == 0 && zone.j >= 0) {
            issues.push_back({
                ValidationResult::ERROR,
                "Invalid cluster index j",
                "boundary_id=" + std::to_string(zone.boundary_id) +
                ", j=" + std::to_string(zone.j) + " does not exist"
            });
        }

        if (zone.radius <= 0) {
            issues.push_back({
                ValidationResult::ERROR,
                "Invalid radius",
                "boundary_id=" + std::to_string(zone.boundary_id) +
                ", radius=" + std::to_string(zone.radius)
            });
        }

        // Проверка центра, если задан
        if (zone.center) {
            for (int d = 0; d < zone.center->size(); ++d) {
                if (std::isnan((*zone.center)[d]) || std::isinf((*zone.center)[d])) {
                    issues.push_back({
                        ValidationResult::ERROR,
                        "Invalid tolerance zone center",
                        "boundary_id=" + std::to_string(zone.boundary_id) +
                        ", dimension=" + std::to_string(d)
                    });
                }
            }
        }
    }

    return issues;
}
```

**Задача 4.5**: Кросс-валидация

```cpp
std::vector<DataValidator::ValidationIssue> DataValidator::validate_cross_references(
    const PointCloud& points,
    const std::optional<NormalCloud>& normals
) {
    std::vector<ValidationIssue> issues;

    if (!normals) {
        return issues;
    }

    // Проверка, что все точки имеют нормали (если normals загружены)
    // Это уже проверено в load_normals через id_to_index

    return issues;
}
```

**Задача 4.6**: Агрегация и обработка результатов валидации

```cpp
std::vector<DataValidator::ValidationIssue> DataValidator::validate_all(
    const PipelineConfig& config,
    const PointCloud& points,
    const std::optional<NormalCloud>& normals,
    const std::vector<ToleranceZone>& tolerance_zones
) {
    std::vector<ValidationIssue> all_issues;

    auto add_issues = [&](auto&& issues) {
        all_issues.insert(all_issues.end(), issues.begin(), issues.end());
    };

    add_issues(validate_config(config));
    add_issues(validate_points(config, points));
    if (normals) {
        add_issues(validate_normals(config, points, *normals));
    }
    add_issues(validate_tolerance_zones(config, points, tolerance_zones));
    add_issues(validate_cross_references(points, normals));

    return all_issues;
}
```

---

### 3.5. Основной загрузчик данных

**Задача 5.1**: Реализовать `InputDataLoader` класс

```cpp
// input_data_loader.hpp
class InputDataLoader {
public:
    explicit InputDataLoader(
        const std::string& config_path,
        ErrorHandlingPolicy error_policy = ErrorHandlingPolicy::TOLERANT,
        LogLevel log_level = LogLevel::INFO
    );

    // Загрузить и валидировать все данные
    LoadedData load();

    // Геттеры
    const PipelineConfig& config() const { return data_.config; }
    const PointCloud& points() const { return data_.points; }
    const std::optional<NormalCloud>& normals() const { return data_.normals; }
    const std::vector<ToleranceZone>& tolerance_zones() const { return data_.tolerance_zones; }
    const std::optional<Metadata>& metadata() const { return data_.metadata; }
    const LoadedData::Timing& timing() const { return data_.timing; }

    // Проверки наличия опциональных данных
    bool has_normals() const { return data_.normals.has_value(); }
    bool has_tolerance_zones() const { return !data_.tolerance_zones.empty(); }
    bool has_metadata() const { return data_.metadata.has_value(); }

    // Получение всех проблем валидации
    const std::vector<DataValidator::ValidationIssue>& validation_issues() const {
        return validation_issues_;
    }

    // Проверка, прошли ли данные валидацию (без ошибок)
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
    Timer timer_;  // утилита для измерения времени

    void load_config();
    void load_points();
    void load_normals();
    void load_tolerance_zones();
    void load_metadata();
    void validate();
    void handle_validation_errors();
};
```

**Задача 5.2**: Реализовать основной метод `load()`

```cpp
LoadedData InputDataLoader::load() {
    logger_.info("Starting data loading from: " + config_path_);

    try {
        // 1. Загрузка конфигурации
        logger_.debug("Loading configuration...");
        load_config();
        logger_.info("Configuration loaded: n_dimensions=" +
                     std::to_string(data_.config.n_dimensions));

        // 2. Загрузка точек
        logger_.debug("Loading points...");
        load_points();
        logger_.info("Loaded " + std::to_string(data_.points.n_points) +
                     " points");

        // 3. Загрузка нормалей (опционально)
        if (!data_.config.input_files.normals.empty()) {
            logger_.debug("Loading normals...");
            load_normals();
            if (data_.normals) {
                logger_.info("Loaded normals for " +
                             std::to_string(data_.normals->n_points) + " points");
            }
        } else {
            logger_.info("Normals file not specified, skipping");
        }

        // 4. Загрузка tolerance_zones (опционально)
        if (!data_.config.input_files.tolerance_zones.empty()) {
            logger_.debug("Loading tolerance zones...");
            load_tolerance_zones();
            logger_.info("Loaded " + std::to_string(data_.tolerance_zones.size()) +
                         " tolerance zones");
        } else {
            logger_.info("Tolerance zones file not specified, skipping");
        }

        // 5. Загрузка metadata (опционально)
        if (!data_.config.input_files.metadata.empty()) {
            logger_.debug("Loading metadata...");
            load_metadata();
            if (data_.metadata) {
                logger_.info("Metadata loaded: " +
                             data_.metadata->description);
            }
        } else {
            logger_.info("Metadata file not specified, skipping");
        }

        // 6. Валидация
        logger_.debug("Validating loaded data...");
        validate();
        logger_.info("Validation complete: " +
                     std::to_string(validation_issues_.size()) + " issues found");

        // 7. Обработка ошибок валидации согласно политике
        handle_validation_errors();

        // 8. Итоговая статистика
        data_.timing.total_time_ms = timer_.elapsed_ms();
        logger_.info("Data loading completed in " +
                     std::to_string(data_.timing.total_time_ms) + " ms");

        return data_;

    } catch (const std::exception& e) {
        logger_.error("Data loading failed: " + std::string(e.what()));
        throw;  // Пробрасываем исключение дальше
    }
}
```

**Задача 5.3**: Реализовать обработку ошибок валидации

```cpp
void InputDataLoader::handle_validation_errors() {
    if (validation_issues_.empty()) {
        return;
    }

    bool has_errors = false;
    for (const auto& issue : validation_issues_) {
        if (issue.severity == DataValidator::ValidationResult::ERROR) {
            has_errors = true;
            logger_.error(issue.message + ": " + issue.details);
        } else if (issue.severity == DataValidator::ValidationResult::WARNING) {
            logger_.warn(issue.message + ": " + issue.details);
        } else {
            logger_.info(issue.message + ": " + issue.details);
        }
    }

    if (has_errors) {
        switch (error_policy_) {
            case ErrorHandlingPolicy::STRICT:
                throw DataValidationError(
                    "Validation failed with " + std::to_string(
                        std::count_if(validation_issues_.begin(), validation_issues_.end(),
                            [](const auto& i) { return i.severity == DataValidator::ValidationResult::ERROR; }
                        )
                    ) + " errors"
                );
            case ErrorHandlingPolicy::TOLERANT:
                logger_.warn("Continuing despite validation errors (tolerant mode)");
                break;
            case ErrorHandlingPolicy::SKIP_INVALID:
                // В будущем: фильтровать некорректные данные
                logger_.warn("SKIP_INVALID mode not fully implemented yet");
                break;
        }
    }
}
```

---

### 3.6. Система логирования

**Задача 6.1**: Создать простой логгер (если spdlog недоступен)

```cpp
// logger.hpp
class Logger {
public:
    enum class Level { DEBUG, INFO, WARN, ERROR };

    static Logger& instance();

    void set_level(Level level);
    void set_output(const std::string& file_path);  // "stderr" или путь к файлу

    void log(Level level, const std::string& message);
    void debug(const std::string& msg) { log(Level::DEBUG, msg); }
    void info(const std::string& msg) { log(Level::INFO, msg); }
    void warn(const std::string& msg) { log(Level::WARN, msg); }
    void error(const std::string& msg) { log(Level::ERROR, msg); }

    // С таймером
    void log_elapsed(const std::string& stage, std::chrono::steady_clock::time_point start);

private:
    Logger();
    ~Logger();

    Level current_level_;
    std::ostream* output_stream_;
    std::ofstream file_stream_;
    std::mutex mutex_;

    std::string level_to_string(Level level) const;
    std::string timestamp() const;
};
```

**Задача 6.2**: Интеграция spdlog (если доступен)

```cpp
#ifdef USE_SPDLOG
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>

class Logger {
public:
    static Logger& instance() {
        static Logger instance;
        return instance;
    }

    void set_level(Level level) {
        auto spdlog_level = spdlog::level::info;
        switch (level) {
            case Level::DEBUG: spdlog_level = spdlog::level::debug; break;
            case Level::INFO:  spdlog_level = spdlog::level::info; break;
            case Level::WARN:  spdlog_level = spdlog::level::warn; break;
            case Level::ERROR: spdlog_level = spdlog::level::err; break;
        }
        spdlog::set_level(spdlog_level);
    }

    void log(Level level, const std::string& message) {
        switch (level) {
            case Level::DEBUG: SPDLOG_DEBUG(message); break;
            case Level::INFO:  SPDLOG_INFO(message); break;
            case Level::WARN:  SPDLOG_WARN(message); break;
            case Level::ERROR: SPDLOG_ERROR(message); break;
        }
    }

    // ... остальное
private:
    std::shared_ptr<spdlog::logger> logger_;
};
#endif
```

---

### 3.7. Утилиты

**Задача 7.1**: Таймер

```cpp
// timer.hpp
class Timer {
public:
    using clock = std::chrono::steady_clock;
    using time_point = std::chrono::steady_clock::time_point;

    void reset() { start_time_ = clock::now(); }
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(
            clock::now() - start_time_
        ).count();
    }
    time_point now() { return clock::now(); }

private:
    time_point start_time_;
};
```

**Задача 7.2**: Исключения

```cpp
// exceptions.hpp
class DataLoaderException : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class FileNotFoundError : public DataLoaderException {
public:
    FileNotFoundError(const std::string& path)
        : DataLoaderException("File not found: " + path) {}
};

class DataFormatError : public DataLoaderException {
public:
    DataFormatError(const std::string& msg) : DataLoaderException(msg) {}
};

class DataValidationError : public DataLoaderException {
public:
    DataValidationError(const std::string& msg) : DataLoaderException(msg) {}
};
```

---

### 3.8. Главная программа и пример использования

**Задача 8.1**: Создать `main.cpp`

```cpp
// main.cpp
#include "data_loading/input_data_loader.hpp"
#include "utils/logger.hpp"

int main(int argc, char* argv[]) {
    try {
        // Парсинг аргументов командной строки
        if (argc < 2) {
            std::cerr << "Usage: " << argv[0] << " <config.yaml> [--output <path>]\n";
            return 1;
        }

        std::string config_path = argv[1];
        std::string output_path = "loaded_data.bin";

        // Парсинг опций
        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--output" && i + 1 < argc) {
                output_path = argv[++i];
            } else if (arg == "--log-level") {
                if (i + 1 < argc) {
                    std::string level = argv[++i];
                    if (level == "debug") Logger::instance().set_level(Logger::Level::DEBUG);
                    else if (level == "info") Logger::instance().set_level(Logger::Level::INFO);
                    else if (level == "warn") Logger::instance().set_level(Logger::Level::WARN);
                    else if (level == "error") Logger::instance().set_level(Logger::Level::ERROR);
                }
            }
        }

        // Настройка логгера
        Logger::instance().set_level(Logger::Level::INFO);
        Logger::instance().set_output("stderr");

        // Загрузка данных
        InputDataLoader loader(config_path);
        LoadedData data = loader.load();

        // Вывод статистики
        std::cout << "\n=== Data Loading Summary ===\n";
        std::cout << "Config: n_dimensions=" << data.config.n_dimensions << "\n";
        std::cout << "Points: " << data.points.n_points << "\n";
        std::cout << "Normals: " << (data.normals ? "yes" : "no") << "\n";
        std::cout << "Tolerance zones: " << data.tolerance_zones.size() << "\n";
        std::cout << "Metadata: " << (data.metadata ? "yes" : "no") << "\n";
        std::cout << "Total time: " << data.timing.total_time_ms << " ms\n";
        std::cout << "Validation issues: " << loader.validation_issues().size() << "\n";
        std::cout << "Valid: " << (loader.is_valid() ? "YES" : "NO") << "\n";

        // Сохранение в бинарный формат (опционально)
        // TODO: реализовать сериализацию LoadedData

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
```

---

## 4. План тестирования

### 4.1. Unit-тесты (Google Test)

**Файлы тестов**:
- `tests/test_config_parser.cpp`
- `tests/test_csv_parser.cpp`
- `tests/test_json_parser.cpp`
- `tests/test_data_validator.cpp`
- `tests/test_input_data_loader.cpp`

**Пример теста**:

```cpp
// tests/test_config_parser.cpp
TEST(ConfigParserTest, ParsesValidConfig) {
    std::string config_path = "tests/data/valid_config.yaml";
    ConfigParser parser(config_path);
    auto config = parser.parse();

    EXPECT_EQ(config.n_dimensions, 3);
    EXPECT_EQ(config.step1.clustering_method, "dbscan");
    EXPECT_FLOAT_EQ(config.step1.dbscan_eps, 0.3f);
    EXPECT_EQ(config.step2.lambda, 1.0f);
    EXPECT_FALSE(config.input_files.normals.empty());
}

TEST(ConfigParserTest, ThrowsOnMissingRequiredField) {
    std::string config_path = "tests/data/missing_field.yaml";
    ConfigParser parser(config_path);
    EXPECT_THROW(parser.parse(), std::invalid_argument);
}

TEST(ConfigParserTest, ThrowsOnInvalidValue) {
    std::string config_path = "tests/data/invalid_eps.yaml";
    ConfigParser parser(config_path);
    EXPECT_THROW(parser.parse(), std::invalid_argument);
}
```

### 4.2. Интеграционные тесты

```cpp
// tests/test_integration.cpp
TEST(IntegrationTest, LoadAllExampleData) {
    InputDataLoader loader("data/example/config.yaml");
    LoadedData data = loader.load();

    // Проверка загруженных данных
    EXPECT_EQ(data.points.n_points, 27);
    EXPECT_EQ(data.points.n_dimensions, 3);
    EXPECT_TRUE(data.normals.has_value());
    EXPECT_EQ(data.normals->n_points, 27);
    EXPECT_FALSE(data.tolerance_zones.empty());
    EXPECT_TRUE(data.metadata.has_value());

    // Проверка валидации
    EXPECT_TRUE(loader.is_valid());
}
```

### 4.3. Тесты производительности

```cpp
// tests/benchmark.cpp
#ifdef NDEBUG
TEST(Benchmark, LoadLargeDataset) {
    InputDataLoader loader("tests/data/large_config.yaml");
    auto start = std::chrono::steady_clock::now();
    LoadedData data = loader.load();
    auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    std::cout << "Loading time: " << elapsed << " s\n";
    // Ожидание: для 100K точек < 10 секунд
    EXPECT_LT(elapsed, 10.0);
}
#endif
```

---

## 5. Документация

### 5.1. Документация кода (Doxygen)

```cpp
/**
 * @brief Загрузчик входных данных для пайплайна смешанной аппроксимации.
 *
 * Класс InputDataLoader отвечает за:
 * - Чтение конфигурационного YAML файла
 * - Загрузку контрольных точек из CSV
 * - Загрузку нормалей (опционально)
 * - Загрузку зон погрешности (опционально)
 * - Загрузку метаданных (опционально)
 * - Валидацию всех данных
 * - Обработку ошибок согласно политике
 *
 * Пример использования:
 * @code
 *   InputDataLoader loader("config.yaml");
 *   LoadedData data = loader.load();
 *
 *   const auto& points = data.points;
 *   std::cout << "Loaded " << points.n_points << " points\n";
 * @endcode
 *
 * @throw DataLoaderException При ошибках загрузки
 * @throw DataValidationError При ошибках валидации (в STRICT режиме)
 */
class InputDataLoader {
    // ...
};
```

### 5.2. Руководство пользователя

Создать `docs/README_DataLoading.md`:

```markdown
# Руководство по загрузке данных

## Быстрый старт

1. Подготовьте файлы в соответствии с форматом:
   - `config.yaml` - конфигурация
   - `points.csv` - контрольные точки (обязательно)
   - `normals.csv` - нормали (опционально)
   - `tolerance_zones.csv` - зоны погрешности (опционально)
   - `metadata.json` - метаданные (опционально)

2. Соберите проект:
   ```bash
   mkdir build && cd build
   cmake .. -DCMAKE_BUILD_TYPE=Release
   cmake --build . --parallel
   ```

3. Запустите загрузчик:
   ```bash
   ./load_data ../data/example/config.yaml --log-level info
   ```

## Формат файлов

### config.yaml
[описание полей...]

### points.csv
[описание колонок...]

### normals.csv
[описание колонок...]

### tolerance_zones.csv
[описание колонок...]

### metadata.json
[описание структуры...]

## Политика обработки ошибок

- **STRICT**: любая ошибка валидации приводит к исключению
- **TOLERANT**: ошибки логируются, загрузка продолжается
- **SKIP_INVALID**: некорректные данные пропускаются (в разработке)

## Логирование

Уровни логирования:
- DEBUG: подробная отладка
- INFO: информационные сообщения
- WARN: предупреждения
- ERROR: ошибки

Настройка:
```bash
./load_data config.yaml --log-level debug 2> load.log
```

## Устранение неполадок

### Ошибка: "Missing required column: x1"
**Причина**: В points.csv отсутствует колонка x1.
**Решение**: Убедитесь, что все координатные колонки присутствуют.

### Ошибка: "Normal not normalized"
**Причина**: Нормаль имеет длину ≠ 1.
**Решение**: Нормализуйте нормали или используйте tolerant режим.

[другие ошибки...]
```

---

## 6. Критерии приёмки

### 6.1. Функциональные требования

- [ ] Успешная загрузка config.yaml со всеми полями
- [ ] Успешная загрузка points.csv с валидацией
- [ ] Успешная загрузка normals.csv (если указан)
- [ ] Успешная загрузка tolerance_zones.csv (если указан)
- [ ] Успешная загрузка metadata.json (если указан)
- [ ] Корректная валидация всех данных
- [ ] Правильная обработка ошибок согласно политике
- [ ] Логирование всех этапов

### 6.2. Производительность

- [ ] Загрузка 10K точек: < 100 мс
- [ ] Загрузка 100K точек: < 1 с
- [ ] Загрузка 1M точек: < 10 с

### 6.3. Качество кода

- [ ] Покрытие unit-тестами: > 80%
- [ ] Отсутствие утечек памяти (Valgrind)
- [ ] Компиляция без предупреждений (-Wall -Wextra -Werror)
- [ ] Соответствие стилю кода (Google C++ Style Guide)

### 6.4. Документация

- [ ] Doxygen документация сгенерирована
- [ ] Руководство пользователя готово
- [ ] Примеры использования работают

---

## 7. План разработки (список задач)

### Неделя 1: Базовый каркас
- [ ] Создание структуры проекта CMake
- [ ] Реализация структур данных (PipelineConfig, PointCloud, etc.)
- [ ] Реализация ConfigParser (базовая версия)
- [ ] Реализация CsvParser (общий класс)
- [ ] Написание первых unit-тестов

### Неделя 2: Загрузка данных
- [ ] Реализация load_points()
- [ ] Реализация load_normals()
- [ ] Реализация load_tolerance_zones()
- [ ] Реализация load_metadata()
- [ ] Интеграция в InputDataLoader::load()
- [ ] Тестирование на примерах

### Неделя 3: Валидация и обработка ошибок
- [ ] Реализация DataValidator
- [ ] Реализация ErrorHandlingPolicy
- [ ] Интеграция валидации в InputDataLoader
- [ ] Тестирование граничных случаев

### Неделя 4: Логирование и утилиты
- [ ] Реализация Logger
- [ ] Реализация Timer
- [ ] Определение исключений
- [ ] Настройка логирования в InputDataLoader

### Неделя 5: Тестирование и отладка
- [ ] Написание unit-тестов (покрытие >80%)
- [ ] Написание интеграционных тестов
- [ ] Тестирование на синтетических данных
- [ ] Профилирование производительности
- [ ] Исправление багов

### Неделя 6: Документация и финализация
- [ ] Генерация Doxygen документации
- [ ] Написание руководства пользователя
- [ ] Создание примеров использования
- [ ] Финализация кода (рефакторинг, комментарии)
- [ ] Подготовка финального отчёта

---

## 8. Риски и их минимизация

| Риск | Вероятность | Влияние | Минимизация |
|------|-------------|---------|-------------|
| Сложность парсинга YAML с вложенными структурами | Средняя | Среднее | Использование yaml-cpp, подробные тесты |
| Проблемы с кодировкой CSV (UTF-8, BOM) | Низкая | Низкое | Явное указание кодировки, обработка BOM |
| Большие CSV файлы не помещаются в память | Средняя | Высокое | Потоковая обработка (строковая), если нужно |
| Несоответствие формата ожидаемому | Высокая | Высокое | Комплексная валидация, понятные сообщения |
| Ошибки нормализации нормалей | Средняя | Среднее | Автоматическая нормализация в TOLERANT режиме |
| Отсутствие некоторых опциональных файлов | Высокая | Низкое | Корректная обработка пустых путей |

---

## 9. Ожидаемые результаты

1. **Рабочий модуль загрузки данных** на C++ с полной валидацией
2. **Интерфейс InputDataLoader** - единая точка входа для загрузки всех входных данных
3. **Поддержка всех форматов**: YAML, CSV, JSON
4. **Гибкая политика обработки ошибок**: STRICT/TOLERANT/SKIP_INVALID
5. **Комплексное логирование** с настраиваемым уровнем детализации
6. **Набор unit- и интеграционных тестов** с покрытием >80%
7. **Документация**: Doxygen, руководство пользователя, примеры
8. **Производительность**: загрузка 100K точек < 1 секунды

---

## 10. Интеграция с последующими шагами

Результат этого подготовительного шага - объект `LoadedData` - будет передан в **Шаг 1 (Инициализация)** для построения иерархии границ.

Интерфейс передачи:

```cpp
// В main или orchestrator:
InputDataLoader loader("config.yaml");
LoadedData data = loader.load();

// Передача в Шаг 1:
Step1Initialization step1(data.config);
BoundaryGraph graph = step1.initialize(
    data.points,
    data.normals,  // может быть std::nullopt
    data.tolerance_zones  // может быть пустым вектором
);
```

`LoadedData` содержит всю необходимую информацию для Шага 1:
- `config` - все параметры пайплайна
- `points` - контрольные точки с cluster_id
- `normals` - нормали (если есть)
- `tolerance_zones` - зоны погрешности (если есть)
- `metadata` - дополнительная информация (не обязательна для Шага 1)

---

## 11. Заключение

Данный план детально описывает реализацию **подготовительного шага** по загрузке и валидации входных данных для пайплайна смешанной аппроксимации границ на C++.

**Ключевые особенности**:
1. **Модульность**: каждый парсер (YAML, CSV, JSON) реализован отдельно
2. **Надёжность**: комплексная валидация на всех этапах
3. **Гибкость**: поддержка опциональных данных, политики обработки ошибок
4. **Производительность**: эффективное чтение и преобразование данных
5. **Тестируемость**: модульная архитектура позволяет легко тестировать каждый компонент
6. **Документированность**: подробные комментарии, Doxygen, руководство пользователя

Реализация этого плана обеспечит **стабильную основу** для последующих шагов пайплайна (Инициализация, Аппроксимация, Пост-обработка, Идентификация).

**Следующие шаги** после реализации:
- Шаг 1: Инициализация (см. `plans/detailed_step1_initialization_cpp_cuda_design.md`)
- Шаг 2: Аппроксимация
- Шаг 3: Пост-обработка
- Шаг 4: Идентификация

---

## Приложения

### A. Пример конфигурационного файла

См. `data/example/config.yaml`

### B. Примеры CSV файлов

См. `data/example/points.csv`, `normals.csv`, `tolerance_zones.csv`

### C. Пример JSON метаданных

См. `data/example/metadata.json`

### D. Список зависимостей

```cmake
# Основные зависимости:
Eigen3 >= 3.3
yaml-cpp >= 0.6.0
nlohmann_json >= 3.2.0
spdlog >= 1.8.0 (опционально)

# Для тестирования:
GTest >= 1.10.0
```

### E. Makefile targets

```makefile
all: build

build:
	 mkdir -p build && cd build && cmake .. && cmake --build . --parallel

test: build
	 cd build && ctest --output-on-failure

clean:
	 rm -rf build

docs:
	 cd docs && doxygen Doxyfile
```

---

**План готов к реализации.**

**Ответственный**: Команда разработки C++

**Сроки**: 6 недель (см. раздел 7)

**Контрольные точки**:
- Конец недели 1: базовый каркас компилируется
- Конец недели 3: загрузчик работает на примерах
- Конец недели 5: все тесты проходят
- Конец недели 6: документация готова
