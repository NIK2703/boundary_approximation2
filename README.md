# Data Loader для пайплайна смешанной аппроксимации границ

Подготовительный шаг для загрузки и валидации входных данных пайплайна смешанной аппроксимации границ.

## Содержание

- [Обзор](#обзор)
- [Форматы входных файлов](#форматы-входных-файлов)
- [Сборка](#сборка)
- [Использование](#использование)
- [Примеры](#примеры)
- [Тестирование](#тестирование)
- [Обработка ошибок](#обработка-ошибок)
- [Устранение неполадок](#устранение-неполадок)

## Обзор

Модуль загрузки данных отвечает за:

- Чтение конфигурационного YAML файла
- Загрузку контрольных точек из CSV
- Загрузку нормалей (опционально)
- Загрузку зон погрешности (опционально)
- Загрузку метаданных (опционально)
- Комплексную валидацию всех данных
- Обработку ошибок согласно политике

**Выход**: Структурированные данные в памяти, готовые для передачи в Шаг 1 (Инициализация).

## Форматы входных файлов

### 1. config.yaml (обязательный)

Главный конфигурационный файл в формате YAML.

Пример:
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

step2:
  lambda: 1.0
  mu: 1.5
  tolerance: 1e-3

step3:
  remove_parallel: true
  merge_similar: true
  min_points: 3

step4:
  strict_mode: false

input_files:
  points: data/points.csv
  normals: data/normals.csv          # опционально
  tolerance_zones: data/tolerance_zones.csv  # опционально
  metadata: data/metadata.json       # опционально

output_files:
  graph: output/final_graph.bin
  identification_api: output/identification_api.bin
```

### 2. points.csv (обязательный)

Контрольные точки с координатами и cluster_id.

Колонки:
- `id` - уникальный идентификатор точки (integer)
- `x1, x2, ..., xn` - координаты (float), где n = n_dimensions
- `cluster_id` - идентификатор кластера (integer, -1 для выбросов)
- `weight` - вес точки (float, опционально, по умолчанию 1.0)

Пример (n_dimensions=3):
```csv
id,x1,x2,x3,cluster_id,weight
0,1.2,3.4,0.8,0,1.0
1,1.5,3.6,0.9,0,1.0
2,4.1,2.3,1.7,1,1.0
```

### 3. normals.csv (опционально)

Нормали к границам.

Колонки:
- `point_id` - идентификатор точки (соответствует id в points.csv)
- `nx, ny, nz, ...` - компоненты нормали (float), количество = n_dimensions
- `confidence` - уверенность в нормали [0, 1] (опционально)

Пример (n_dimensions=3):
```csv
point_id,nx,ny,nz,confidence
0,0.18,0.12,0.28,0.95
1,0.15,0.10,0.25,0.94
```

**Требование**: нормали должны быть нормализованы (длина ≈ 1.0).

### 4. tolerance_zones.csv (опционально)

Зоны погрешности для границ.

Колонки:
- `boundary_id` - идентификатор границы (integer)
- `i`, `j` - индексы областей Θᵢ и Θⱼ (integer)
- `radius` - радиус шара погрешности (float, > 0)
- `center_x1, center_x2, ...` - координаты центра (float, опционально)

Пример (n_dimensions=3):
```csv
boundary_id,i,j,radius,center_x1,center_x2,center_x3
0,0,1,0.15,2.8,3.0,1.2
```

### 5. metadata.json (опционально)

Метаданные набора данных в формате JSON.

Пример:
```json
{
  "description": "Синтетические 3D данные",
  "source": "synthetic_generator",
  "n_dimensions": 3,
  "n_points": 100,
  "n_clusters": 5,
  "coordinate_system": {
    "axis_names": ["x", "y", "z"],
    "units": ["mm", "mm", "mm"]
  }
}
```

## Сборка

### Требования

- CMake 3.18+
- Компилятор C++17 (GCC 7+, Clang 5+, MSVC 2017+)
- Eigen3 (линейная алгебра)
- yaml-cpp (парсинг YAML)
- nlohmann_json (парсинг JSON)
- (опционально) spdlog (продвинутое логирование)
- (опционально) Google Test (тестирование)

### Ubuntu/Debian

```bash
# Установка зависимостей
sudo apt-get update
sudo apt-get install -y cmake g++ libeigen3-dev libyaml-cpp-dev nlohmann-json3-dev libspdlog-dev libgtest-dev

# Сборка
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --parallel
```

### Windows (MSVC)

```powershell
# Установка зависимостей через vcpkg (рекомендуется)
vcpkg install eigen3 yaml-cpp nlohmann-json spdlog gtest

# Сборка
mkdir build && cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake -DCMAKE_BUILD_TYPE=Release
cmake --build . --config Release --parallel
```

### macOS

```bash
# Установка зависимостей через Homebrew
brew install cmake eigen yaml-cpp nlohmann-json spdlog googletest

# Сборка
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --parallel
```

## Использование

### Базовый запуск

```bash
./load_data path/to/config.yaml
```

### С опциями

```bash
./load_data data/example/config.yaml \
  --log-level debug \
  --error-policy tolerant \
  --output output/
```

### Опции командной строки

- `--log-level <level>` - уровень логирования: `debug`, `info`, `warn`, `error` (по умолчанию: `info`)
- `--error-policy <policy>` - политика обработки ошибок: `strict`, `tolerant`, `skip_invalid` (по умолчанию: `tolerant`)
- `--output <path>` - выходная директория (по умолчанию: `output/`)
- `--help` - показать справку

### Пример вывода

```
=== Mixed Approximation Data Loader ===

[INFO] [2024-01-15 10:30:00.123] Starting data loading from: data/example/config.yaml
[DEBUG] [2024-01-15 10:30:00.124] Loading configuration...
[INFO] [2024-01-15 10:30:00.150] Configuration loaded: n_dimensions=3
[DEBUG] [2024-01-15 10:30:00.151] Loading points...
[INFO] [2024-01-15 10:30:00.200] Loaded 27 points
...

=== Loading Summary ===
Configuration:
  Dimensions: 3
  Clustering method: dbscan
  Axes method: conditional_variance

Points:
  Total: 27
  Dimensions: 3
  Clusters: 4
    Cluster 0: 7 points
    Cluster 1: 7 points
    Cluster 2: 7 points
    Cluster 3: 6 points

Normals: YES (27 vectors)

Tolerance Zones: 6
  Boundary 0: Θ0 ↔ Θ1, radius=0.15, center=(2.8, 3, 1.2)
  ...

Metadata: YES
  Description: Синтетические 3D данные с четырьмя кластерами
  ...

Timing (ms):
  Config: 25.3
  Points: 45.1
  Normals: 12.7
  Tolerance zones: 5.2
  Metadata: 1.8
  Validation: 8.4
  Total: 98.5

Validation:
  Valid: YES
  Issues: 0

Data loaded successfully!
Ready to pass to Step 1 (Initialization).
```

## Примеры

### Пример 1: Загрузка тестовых данных

```bash
./load_data data/example/config.yaml --log-level info
```

### Пример 2: Загрузка с пользовательскими данными

1. Подготовьте файлы в соответствии с форматами (см. выше)
2. Запустите:
```bash
./load_data my_project/config.yaml --output my_project/results/
```

### Пример 3: Интеграция в C++ код

```cpp
#include "data_loading/input_data_loader.hpp"

int main() {
    try {
        InputDataLoader loader("config.yaml");
        LoadedData data = loader.load();

        // Использование данных
        const auto& points = data.points;
        std::cout << "Loaded " << points.n_points << " points\n";

        // Передача в Шаг 1
        // Step1Initialization step1(data.config);
        // BoundaryGraph graph = step1.initialize(points, data.normals, data.tolerance_zones);

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
```

## Тестирование

### Запуск тестов

```bash
# Сборка с тестами
cmake -B build -DBUILD_TESTS=ON
cmake --build build

# Запуск тестов
cd build && ctest --output-on-failure
# или
./tests/run_tests
```

### Покрытие тестов

- Unit-тесты для каждого парсера (ConfigParser, CsvParser, JsonParser)
- Unit-тесты для DataValidator
- Интеграционные тесты для InputDataLoader
- Тесты на граничные случаи и обработку ошибок

## Обработка ошибок

### Политики обработки ошибок

1. **STRICT** - любая ошибка валидации приводит к исключению
2. **TOLERANT** - ошибки логируются, загрузка продолжается (некоторые ошибки могут быть исправлены автоматически)
3. **SKIP_INVALID** - некорректные данные пропускаются (в разработке)

### Типы ошибок

- `FileNotFoundError` - файл не найден
- `DataFormatError` - ошибка формата данных (некорректные значения, отсутствующие колонки)
- `DataValidationError` - ошибка валидации (в STRICT режиме)
- `YamlParseError` - ошибка парсинга YAML
- `CsvParseError` - ошибка парсинга CSV

### Пример обработки

```cpp
try {
    InputDataLoader loader("config.yaml", ErrorHandlingPolicy::TOLERANT);
    LoadedData data = loader.load();

    if (!loader.is_valid()) {
        // Есть предупреждения или ошибки
        for (const auto& issue : loader.validation_issues()) {
            std::cerr << "[" << static_cast<int>(issue.severity) << "] "
                      << issue.message << ": " << issue.details << "\n";
        }
    }

    // Продолжаем работу с данными
    // ...

} catch (const DataLoaderException& e) {
    std::cerr << "Failed to load data: " << e.what() << std::endl;
    return 1;
}
```

## Устранение неполадок

### Ошибка: "Missing required column: x1"

**Причина**: В файле points.csv отсутствует обязательная колонка x1.

**Решение**: Убедитесь, что все координатные колонки присутствуют и именуются как x1, x2, ..., xn.

### Ошибка: "Normal not normalized"

**Причина**: Нормаль имеет длину, отличную от 1.0.

**Решение**: Нормализуйте нормали в файле или используйте tolerant режим, который автоматически нормализует.

### Ошибка: "Dimension mismatch"

**Причина**: n_dimensions в config.yaml не соответствует количеству координатных колонок в CSV файлах.

**Решение**: Проверьте, что n_dimensions совпадает с количеством колонок x1..xn в points.csv и n1..nn в normals.csv.

### Ошибка компиляции: "cannot find -lyaml-cpp"

**Причина**: yaml-cpp не установлен или не найден.

**Решение**: Установите yaml-cpp и убедитесь, что CMake может его найти (см. раздел Сборка).

### Ошибка: "Failed to load CSV file"

**Причина**: Файл не существует или недоступен для чтения.

**Решение**: Проверьте пути к файлам в config.yaml и права доступа.

## Производительность

### Ожидаемое время загрузки

- 10K точек: < 100 мс
- 100K точек: < 1 с
- 1M точек: < 10 с

### Оптимизация

- Используйте Release сборку (`-DCMAKE_BUILD_TYPE=Release`)
- Для очень больших файлов (>1M точек) убедитесь, что достаточно оперативной памяти
- Логирование уровня DEBUG замедляет выполнение

## Лицензия

[Указать лицензию]

## Контакты

[Информация о контактах/поддержке]
