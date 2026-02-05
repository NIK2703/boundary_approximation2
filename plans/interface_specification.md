# Спецификация интерфейсов для метода смешанной аппроксимации границ

## 1. Единые структуры данных

### 1.1. BoundaryGraph

Главная структура, передаваемая между всеми шагами.

```cpp
struct BoundaryGraph {
    // Метаданные
    int n_dimensions;                    // n
    std::vector<int> projection_axes;    // [l1, l2, ..., ln]

    // Узлы графа
    std::unordered_map<NodeId, NodeData> nodes;

    // Индексация по уровням (1..n)
    std::vector<std::vector<NodeId>> level_nodes;

    // Конфигурация пайплайна
    PipelineConfig config;
};
```

### 1.2. NodeId

Уникальный идентификатор узла (границы).

```cpp
struct NodeId {
    int i;                    // индекс области Θᵢ
    int j;                    // индекс соседней области Θⱼ
    std::vector<int> q;      // индексы проекций [q1, q2, ..., q_s], s = уровень - 1

    bool operator==(const NodeId& other) const;
    size_t hash() const;
};

// Хэш-функция для unordered_map
struct NodeIdHash {
    size_t operator()(const NodeId& id) const;
};
```

**Формат**:
- Уровень 1: `(i, j, q1)` → `q = {q1}`
- Уровень 2: `(i, j, q1, q2)` → `q = {q1, q2}`
- Уровень s: `(i, j, q1, ..., q_s)` → `q = {q1, ..., q_s}`

### 1.3. NodeData

Данные узла графа.

```cpp
struct NodeData {
    NodeId id;                    // идентификатор
    int level;                   // уровень иерархии (1..n)
    NodeId parent_id;            // родительский узел (пустой для корня)
    std::vector<NodeId> children_ids;  // дочерние узлы

    Domain domain;               // Ωᵢq₁...qₛ - домен в E_{n-s}
    Orientation orientation;     // UPPER (p=0) или LOWER (p=1)

    std::vector<int> point_indices;  // индексы исходных контрольных точек

    // Заполняется на Шаге 2, nullptr на Шаге 1
    std::unique_ptr<ApproximationResult> approx_result;
};
```

### 1.4. Domain

Границы домена.

```cpp
struct Domain {
    Eigen::VectorXd min;   // нижние границы по каждой координате
    Eigen::VectorXd max;   // верхние границы

    int dimensionality() const { return min.size(); }
    float volume() const;  // произведение (max - min)
};
```

### 1.5. ApproximationResult

Результат аппроксимации.

```cpp
struct ApproximationResult {
    ApproximationType type;  // POLY_RBF, BSPLINE, HIGH_DEG_POLY, PURE_RBF
    float quality_metric;    // J = J₁ + λJ₂ + μJ₃
    VerificationReport verification;  // результаты верификации

    std::unique_ptr<ApproximationFunction> function;
};
```

### 1.6. ApproximationFunction

Абстрактный класс для функций A(x').

```cpp
class ApproximationFunction {
public:
    virtual ~ApproximationFunction() = default;
    virtual float evaluate(const Eigen::VectorXd& x) const = 0;
    virtual Eigen::VectorXd gradient(const Eigen::VectorXd& x) const = 0;
    virtual Eigen::MatrixXd hessian(const Eigen::VectorXd& x) const = 0;
    virtual Domain get_domain() const = 0;

    // Сериализация/десериализация
    virtual void serialize(std::ostream& os) const = 0;
    static std::unique_ptr<ApproximationFunction> deserialize(std::istream& is);
};
```

### 1.7. VerificationReport

Результаты верификации.

```cpp
struct VerificationReport {
    bool topology_ok;         // Свойства 3-6
    bool tolerance_ok;        // Γ ⊂ Δᵢⱼ
    bool continuity_ok;       // непрерывность на границах
    bool no_oscillations;     // нет ложных экстремумов

    float max_deviation;      // максимальное отклонение от контрольных точек
    float tolerance_violation; // максимальное нарушение Δᵢⱼ

    std::vector<std::string> errors;  // подробности при failures

    bool is_valid() const {
        return topology_ok && tolerance_ok && continuity_ok && no_oscillations;
    }
};
```

### 1.8. PipelineConfig

Общая конфигурация пайплайна.

```cpp
struct PipelineConfig {
    // Общие
    int n_dimensions;
    int random_seed;
    std::string checkpoint_dir;
    bool resume;
    ErrorHandlingPolicy error_policy;  // STRICT, TOLERANT, SKIP_INVALID
    LogLevel log_level;

    // Шаг 1
    struct {
        ClusteringMethod clustering_method;
        float dbscan_eps;
        int dbscan_min_samples;
        AxesSelectionMethod axes_method;
        int axes_bins;
    } step1;

    // Шаг 2
    struct {
        float lambda;
        float mu;
        int max_attempts;
        bool auto_select_type;
        int max_degree;
        int max_rbf_centers;
    } step2;

    // Шаг 3
    struct {
        bool remove_parallel;
        bool merge_similar;
        float similarity_tolerance;
        bool remove_sparse;
        int min_points;
    } step3;

    // Шаг 4
    struct {
        bool strict_mode;
        float boundary_tolerance;
    } step4;
};
```

### 1.9. Orientation

```cpp
enum class Orientation {
    UPPER = 0,  // p=0, верхняя граница: A(x') ≥ xₗ
    LOWER = 1   // p=1, нижняя граница: A(x') ≤ xₗ
};
```

---

## 2. Политика обработки ошибок

```cpp
enum class ErrorHandlingPolicy {
    STRICT,       // бросать исключение при любой ошибке
    TOLERANT,     // логировать, пропускать, продолжать
    SKIP_INVALID  // пропускать некорректные узлы, но завершать шаг
};
```

### 2.1. Обработка на шагах

**Шаг 1**:
- Ошибка валидации входных данных → `STRICT`: исключение, `TOLERANT`: логировать и вернуть пустой граф
- Ошибка кластеризации → `STRICT`: исключение, `TOLERANT`: пропустить кластер, продолжить

**Шаг 2**:
- Верификация не пройдена → `STRICT`: исключение после max_attempts, `TOLERANT`: использовать лучший результат с предупреждением
- Ошибка решения QP → `STRICT`: исключение, `TOLERANT`: попробовать альтернативный солвер или метод

**Шаг 3**:
- Нарушение согласованности → `STRICT`: исключение, `TOLERANT`: логировать, попытаться исправить (пересчитать)
- Ошибка сериализации → всегда исключение (критично)

**Шаг 4**:
- Узел не найден → `STRICT`: исключение, `TOLERANT`: вернуть пустой список областей
- Функция не определена → аналогично
- Нарушение топологии → `STRICT`: исключение, `TOLERANT`: вернуть все возможные области

---

## 3. Checkpoint'ы

### 3.1. Формат

```cpp
struct Checkpoint {
    uint32_t magic = 0xBADBOUND;
    uint32_t version = 1;
    int step;                    // номер шага (1-4)
    BoundaryGraph graph;         // состояние графа
    std::string timestamp;       // время создания
    std::vector<std::string> logs;  // последние логи
};
```

### 3.2. Менеджер checkpoint'ов

```cpp
class CheckpointManager {
public:
    void save(int step, const BoundaryGraph& graph, const std::string& path);
    std::optional<BoundaryGraph> load(int step, const std::string& path);
    bool exists(int step, const std::string& dir);
    void clear(const std::string& dir);
};
```

**Авто-save**:
- После Шага 1: `checkpoint_step1.bin`
- После Шага 2 (после каждого уровня): `checkpoint_step2_level_{lvl}.bin`
- После Шага 3: `checkpoint_step3.bin`

**Восстановление**:
- При запуске с `config.resume = true` и `config.checkpoint_dir` заданным:
  - Найти последний checkpoint для текущего шага
  - Загрузить граф и продолжить с этого шага

---

## 4. Логирование

### 4.1. Уровни

```cpp
enum class LogLevel {
    DEBUG,   // подробная отладка
    INFO,    // информационные сообщения
    WARN,    // предупреждения (но ошибки не фатальны)
    ERROR    // ошибки (фатальные или нет)
};
```

### 4.2. Logger

```cpp
class Logger {
public:
    static Logger& instance();

    void set_level(LogLevel level);
    void set_output(const std::string& file);  // "stderr" или путь

    void log(LogLevel level, const std::string& message);
    void debug(const std::string& msg) { log(LogLevel::DEBUG, msg); }
    void info(const std::string& msg) { log(LogLevel::INFO, msg); }
    void warn(const std::string& msg) { log(LogLevel::WARN, msg); }
    void error(const std::string& msg) { log(LogLevel::ERROR, msg); }

    // С таймером
    void log_elapsed(const std::string& stage, std::chrono::steady_clock::time_point start);
};
```

### 4.3. Использование

```cpp
void SomeClass::someMethod() {
    auto start = std::chrono::steady_clock::now();

    logger.info("Starting processing node " + node_id.to_string());

    // ... работа ...

    logger.log_elapsed("Node processing", start);
}
```

---

## 5. Взаимодействие шагов

### 5.1. Поток данных

```
Шаг 1: Инициализация
Вход: PointCloud (точки, нормали)
Выход: BoundaryGraph (nodes, point_indices, без approx_result)
Checkpoint: checkpoint_step1.bin

Шаг 2: Аппроксимация
Вход: BoundaryGraph (из Шага 1)
Выход: BoundaryGraph (заполнен approx_result для всех узлов)
Checkpoint: checkpoint_step2_level_{lvl}.bin (после каждого уровня)

Шаг 3: Пост-обработка
Вход: BoundaryGraph (из Шага 2)
Выход: BoundaryGraph (упрощённый, финальный)
Checkpoint: checkpoint_step3.bin

Шаг 4: Идентификация
Вход: BoundaryGraph (из Шага 3) + точка x₀
Выход: std::vector<int> (номера областей)
Checkpoint: не требуется (быстрые операции)
```

### 5.2. API пайплайна

```cpp
class MixedApproximationPipeline {
public:
    explicit MixedApproximationPipeline(const PipelineConfig& config);
    ~MixedApproximationPipeline();

    // Шаг 1
    BoundaryGraph step1_initialize(const PointCloud& points, const PointCloud& normals);
    BoundaryGraph step1_resume();  // из checkpoint

    // Шаг 2
    BoundaryGraph step2_approximate(const BoundaryGraph& graph);
    BoundaryGraph step2_resume(int level);  // продолжить с уровня

    // Шаг 3
    BoundaryGraph step3_postprocess(const BoundaryGraph& graph);

    // Шаг 4
    std::vector<int> step4_identify(const BoundaryGraph& graph, const Eigen::VectorXd& x0);

    // Утилиты
    void save_graph(const BoundaryGraph& graph, const std::string& path);
    BoundaryGraph load_graph(const std::string& path);

private:
    PipelineConfig config;
    CheckpointManager checkpoint_mgr;
    Logger logger;
};
```

---

## 6. Сериализация

### 6.1. Бинарный формат BoundaryGraph

```
Заголовок:
  magic: uint32 = 0xBADBOUND
  version: uint32 = 2
  n: uint32
  total_nodes: uint32
  total_levels: uint32
  projection_axes: uint32[n]

Узлы (total_nodes записей):
  NodeId:
    i: int32
    j: int32
    q_len: uint32
    q: int32[q_len]
  NodeData:
    level: uint32
    orientation: uint8 (0=UPPER, 1=LOWER)
    domain_dims: uint32
    domain_min: float[domain_dims]
    domain_max: float[domain_dims]
    point_count: uint32
    point_indices: int32[point_count]
    parent_q_len: uint32
    parent_q: int32[parent_q_len]  // или специальный код для "нет родителя"
    children_count: uint32
    children: [каждый child - NodeId]
  ApproximationResult (если approx_result != nullptr):
    type: uint32
    quality_metric: float
    verification: 4×bool + 3×float + errors_len
    function: сериализация конкретного типа
```

### 6.2. Конфигурация

YAML-файл `config.yaml`:

```yaml
pipeline:
  n_dimensions: 5
  random_seed: 42
  checkpoint_dir: ./checkpoints
  resume: false
  error_policy: tolerant
  log_level: info

step1:
  clustering:
    method: dbscan
    eps: 0.5
    min_samples: 10
  axes:
    method: conditional_variance
    bins: 10

step2:
  lambda: 1.0
  mu: 1.0
  max_attempts: 5
  auto_select_type: true
  max_degree: 5
  max_rbf_centers: 50

step3:
  remove_parallel: true
  merge_similar: true
  similarity_tolerance: 1.0e-4
  remove_sparse: true
  min_points: 3

step4:
  strict_mode: false
  boundary_tolerance: 1.0e-6
```

---

## 7. Критерии совместимости

Все шаги должны использовать:
1. `BoundaryGraph` как основной контейнер
2. `NodeId` с хэшированием для unordered_map
3. `Orientation` (UPPER/LOWER) вместо `p` (0/1)
4. `PipelineConfig` для всех параметров
5. `Logger` для всех сообщений
6. `CheckpointManager` для сохранения состояния
7. `ErrorHandlingPolicy` для обработки ошибок

Любые отклонения от этой спецификации должны быть документированы и обоснованы.
