# Детализированный подплан: Шаг 3 - ПОСТ-ОБРАБОТКА И ФИНАЛИЗАЦИЯ (C++/CUDA)

## Обзор

Шаг 3 выполняет финальную обработку иерархического графа границ после построения аппроксимаций на Шаге 2. Основные задачи:
1. Удаление избыточных границ (параллельных осям проекций)
2. Проверка глобальной топологической согласованности графа
3. Оптимизация структуры графа (слияние, упрощение)
4. Сериализация результатов для использования в алгоритме идентификации

**Вход**:
- `HierarchyBuilder::Result` с заполненными `ApproximationResult` для каждого узла
- Все функции Aᵢq₁...qₛⱼₚ(x') построены и верифицированы

**Выход**:
- Оптимизированный граф `FinalBoundaryGraph`
- Статистика и отчёт
- Сериализованные данные для алгоритма идентификации (Шаг 4)

---

## 3.1. Теоретическое обоснование удаления границ

### 3.1.1. Условие параллельности (Paper 1, Свойство 4)

Из модели (формула 8):
```
Если для границы Γ_{q1...qs}^{ijp} выполнено:
(x, y) = 0, x ∈ Γ_{q1...qs}^{ijp}, y ∈ W_s E_n
то Γ_{q1...qs}^{ijp} не нужно хранить.
```

**Интерпретация**:
- Γ - граница размерности n-s
- W_s E_n - подпространство, ортогональное первым s осям проекций
- Условие (x, y) = 0 для всех y ∈ W_s E_n означает, что Γ параллельна осям x_{l_{s+1}}, ..., x_{l_n}
- Такие границы соответствуют минимальным/максимальным значениям параметров и восстанавливаются автоматически

### 3.1.2. Практическая проверка

Для границы уровня s (s ≥ 2) с функцией:
```
x_{l_s} = A_{q1...qs}^{ijp}(x''), x'' ∈ Ω_{q1...qs}^{ij}
```

**Условие параллельности**:
- Если A не зависит от некоторых координат x'' (т.е. ∂A/∂x''_k = 0 для всех k)
- Или если домен Ω вырожден в этих координатах (размер 0)
- Тогда граница параллельна соответствующим осям

**Пример**:
- Уровень 2 (n-2): граница в E_{n-2}^{l1,l2}
- Если A_{q1q2}^{ijp} не зависит от x_{l3}, ..., x_{l_{n-1}} → параллельна осям l3..ln
- Такие границы можно удалить, так как они определяются min/max по этим осям

### 3.1.3. Алгоритм проверки

Для каждого узла графа (уровень s ≥ 2):
1. Получить функцию A(x'') и домен Ω
2. Проверить, зависит ли A от всех координат x''
   - Для полиномов: проверить коэффициенты при переменных
   - Для RBF/сплайнов: вычислить градиент в нескольких точках, проверить норму
3. Проверить, не вырожден ли домен по каким-то осям (размер 0)
4. Если хотя бы одно условие → граница параллельна → удалить

**Обоснование**:
- Удаление параллельных границ упрощает граф без потери информации
- Согласно модели, такие границы восстанавливаются через min/max параметров
- Упрощение графа ускоряет алгоритм идентификации (Paper 2)

---

## 3.2. Алгоритм пост-обработки

### 3.2.1. Общая схема

```
Алгоритм PostprocessGraph(hierarchy, config):

1. УДАЛЕНИЕ ПАРАЛЛЕЛЬНЫХ ГРАНИЦ:
   Для каждого узла уровня s ≥ 2:
       Если isParallelToAxes(node):
           Удалить узел из графа
           Перенести его дочерние узлы к родителю (если нужно)

2. ПРОВЕРКА ГЛОБАЛЬНОЙ СОГЛАСОВАННОСТИ:
   Для каждой пары соседних узлов (i,j):
       Проверить непрерывность A на общей границе
       Если нарушена → пометить для исправления

3. УПРОЩЕНИЕ ГРАФА (опционально):
   - Объединить узлы с одинаковыми функциями A
   - Удалить узлы с очень малым количеством точек
   - Сжать иерархию (если есть пустые уровни)

4. СТАТИСТИКА И ОТЧЁТ:
   - Подсчитать оставшиеся узлы по уровням
   - Вычислить общее число границ
   - Сгенерировать отчёт об удалённых границах

5. СЕРИАЛИЗАЦИЯ:
   - Сохранить финальный граф в бинарный формат
   - Экспортировать метаданные для алгоритма идентификации

ВОЗВРАТ: FinalBoundaryGraph
```

### 3.2.2. Проверка параллельности

**Инструменты**: Eigen, численное дифференцирование

**Детали реализации**:

```cpp
bool isParallelToAxes(
    const NodeData& node,
    const std::vector<int>& projection_axes
) {
    const auto& func = node.approx_result->function;
    const auto& domain = node.region.domain_bounds;
    int n_domain = domain.first.size();  // размерность домена
    int level = node.level;  // уровень иерархии (s)
    
    if (n_domain == 0) return true;  // 0D точка - всегда параллельна
    
    // Для уровня 1 (n-1) параллельность не проверяется (это основные границы)
    if (level == 1) return false;
    
    // Оси, вдоль которых должна быть параллельность: l_{level}, ..., l_{n-1}
    // (т.е. все оси, кроме первых (level-1))
    // Домен Ω размерности n-level, соответствует осям l_{level}, ..., l_{n-1}
    
    // 1. Проверить, зависит ли A от всех координат домена
    // Вычислить градиент в нескольких точках (не только в центре)
    Eigen::VectorXd center = (domain.first + domain.second) / 2.0;
    Eigen::VectorXd grad_center = func.gradient(center);
    
    // Также проверить в углах домена (чтобы выявить локальные зависимости)
    std::vector<Eigen::VectorXd> test_points = {
        center,
        domain.first,
        domain.second,
        (domain.first + domain.second) / 2.0 + 0.25 * (domain.second - domain.first) * Eigen::VectorXd::Random(n_domain, 1)
    };
    
    for (const auto& point : test_points) {
        Eigen::VectorXd grad = func.gradient(point);
        float grad_norm = grad.norm();
        
        if (grad_norm < 1e-6f) {
            // Градиент почти нулевой → A почти константа → параллельна всем осям
            return true;
        }
        
        // 2. Проверить, есть ли координаты с нулевой производной
        for (int i = 0; i < n_domain; ++i) {
            if (std::abs(grad(i)) < 1e-5f) {
                // A не зависит от x'_i → параллельна соответствующей оси
                // Но нужно убедиться, что это именно те оси, по которым должна быть параллельность
                // Для уровня s: домен Ω ⊂ E_{n-s}^{l_s, ..., l_{n-1}}
                // Если A не зависит от координаты i, то граница параллельна соответствующей оси
                return true;
            }
        }
    }
    
    // 3. Проверить вырожденность домена
    for (int i = 0; i < n_domain; ++i) {
        if (std::abs(domain.second[i] - domain.first[i]) < 1e-6f) {
            // Домен вырожден по оси i → A не определена по этой координате → параллельна
            return true;
        }
    }
    
    // 4. Дополнительная проверка: вычислить A в нескольких точках на границе домена
    // и проверить, что значения не меняются вдоль некоторых направлений
    // (это сложнее, обычно достаточно проверки градиента)
    
    return false;  // не параллельна
}
```

**Обоснование**:
- Градиент в центре даёт информацию о зависимости A от координат
- Порог 1e-6 для численной устойчивости
- Вырожденный домен (размер 0) означает, что A не определена по этой координате

### 3.2.3. Удаление узла и перестройка связей

**Инструменты**: C++ STL (unordered_map, vector)

**Детали реализации**:

```cpp
void removeNodeAndReparent(
    HierarchyBuilder::Result& hierarchy,
    const NodeId& node_id) {
    
    auto& nodes = hierarchy.nodes;
    auto& level_nodes = hierarchy.level_nodes;
    
    auto it = nodes.find(node_id);
    if (it == nodes.end()) return;
    
    const NodeData& node = it->second;
    int level = node.level;
    NodeId parent_id = node.parent_id;
    const auto& children = node.children_ids;
    
    // 1. Перенести детей к родителю (если есть)
    if (parent_id != NodeId()) {
        auto& parent = nodes.at(parent_id);
        parent.children_ids.insert(
            parent.children_ids.end(),
            children.begin(), children.end()
        );
        
        // Обновить parent_id у детей
        for (const auto& child_id : children) {
            nodes.at(child_id).parent_id = parent_id;
        }
    } else {
        // Узел был корнем - его дети становятся новыми корнями
        for (const auto& child_id : children) {
            nodes.at(child_id).parent_id = NodeId();  // пустой
        }
    }
    
    // 2. Удалить узел из nodes
    nodes.erase(it);
    
    // 3. Удалить из level_nodes[level]
    auto& level_vec = level_nodes[level];
    level_vec.erase(
        std::remove(level_vec.begin(), level_vec.end(), node_id),
        level_vec.end()
    );
    
    // 4. Если уровень стал пустым, сдвинуть последующие уровни
    if (level_vec.empty() && level < hierarchy.total_levels) {
        shiftLevelsDown(hierarchy, level);
    }
}
```

**Обоснование**:
- При удалении узла его дети должны "подняться" на уровень родителя
- Сохраняется иерархическая структура, просто становится менее глубокой
- Пустые уровни удаляются для компактности

### 3.2.4. Проверка глобальной согласованности

**Инструменты**: Eigen, рекурсивный обход графа

**Детали реализации**:

Для каждой пары соседних узлов (i, j), разделяющих общую границу:
1. Найти общую границу в иерархии (узлы с общими индексами)
2. Выбрать точку x' на границе доменов Ω_i и Ω_j
3. Вычислить A_i(x') и A_j(x')
4. Проверить: |A_i(x') - A_j(x')| < ε (например, 1e-3)
5. Если нарушение → пометить узлы для пересчёта

**Алгоритм**:
```cpp
void checkGlobalConsistency(
    const HierarchyBuilder::Result& hierarchy,
    std::vector<std::pair<NodeId, NodeId>>& inconsistent_pairs) {
    
    // Пройти по всем границам (всем узлам)
    for (const auto& [node_id, node_data] : hierarchy.nodes) {
        const NodeId& parent_id = node_data.parent_id;
        if (parent_id == NodeId()) continue;
        
        const NodeData& parent = hierarchy.nodes.at(parent_id);
        
        // Найти точку на границе доменов
        Eigen::VectorXd boundary_point = findBoundaryPoint(
            parent.region.domain_bounds,
            node.region.domain_bounds
        );
        
        // Вычислить A на границе
        float A_parent = parent.approx_result->function->evaluate(boundary_point);
        float A_child = node.approx_result->function->evaluate(boundary_point);
        
        if (std::abs(A_child - A_parent) > 1e-3f) {
            inconsistent_pairs.emplace_back(parent_id, node_id);
        }
    }
}
```

**Обоснование**:
- Согласованность на границах доменов необходима для топологических свойств
- Нарушение приводит к разрывам или наложению поверхностей
- Выявленные пары нужно вернуть на Шаг 2 для перерасчёта

---

## 3.3. Упрощение графа

### 3.3.1. Объединение узлов с одинаковыми функциями

**Инструменты**: хэширование, сравнение функций

**Детали реализации**:

Если два соседних узла (братья) имеют практически одинаковые функции A:
- Вычислить расстояние между функциями: max_{x'∈common_boundary} |A₁(x') - A₂(x')|
- Если < ε (например, 1e-4), объединить их:
  - Удалить один узел
  - Объединить множества контрольных точек
  - Перестроить функцию для объединённого узла (или выбрать одну)

**Алгоритм**:
```cpp
void mergeSimilarSiblings(
    HierarchyBuilder::Result& hierarchy,
    float tolerance = 1e-4f) {
    
    // Группировка братьев по родителю
    std::unordered_map<NodeId, std::vector<NodeId>> siblings;
    for (const auto& [node_id, node_data] : hierarchy.nodes) {
        siblings[node_data.parent_id].push_back(node_id);
    }
    
    // Для каждой группы братьев
    for (const auto& [parent_id, siblings_list] : siblings) {
        if (siblings_list.size() < 2) continue;
        
        // Попарное сравнение
        std::vector<bool> to_remove(siblings_list.size(), false);
        for (size_t i = 0; i < siblings_list.size(); ++i) {
            if (to_remove[i]) continue;
            
            for (size_t j = i + 1; j < siblings_list.size(); ++j) {
                if (to_remove[j]) continue;
                
                const auto& node_i = hierarchy.nodes.at(siblings_list[i]);
                const auto& node_j = hierarchy.nodes.at(siblings_list[j]);
                
                float max_diff = computeMaxDifference(
                    node_i.approx_result->function,
                    node_j.approx_result->function,
                    node_i.region.domain_bounds,  // или общая граница
                    node_j.region.domain_bounds
                );
                
                if (max_diff < tolerance) {
                    // Объединить j в i
                    mergeNodes(hierarchy, siblings_list[i], siblings_list[j]);
                    to_remove[j] = true;
                }
            }
        }
        
        // Удалить помеченные узлы
        for (size_t i = 0; i < siblings_list.size(); ++i) {
            if (to_remove[i]) {
                removeNodeAndReparent(hierarchy, siblings_list[i]);
            }
        }
    }
}
```

**Обоснование**:
- Слишком мелкие различия между границами могут быть артефактами аппроксимации
- Объединение упрощает граф, ускоряет идентификацию
- Требует осторожности: не потерять реальные различия

### 3.3.2. Удаление узлов с малым числом точек

**Инструменты**: проверка `point_indices.size()`

**Детали реализации**:
- Порог: `min_points_per_node = 3` (минимум для аппроксимации)
- Если `node.point_indices.size() < min_points_per_node`:
  - Проверить, является ли узел выбросом (нет детей, изолирован)
  - Если да → удалить, точки вернуть родителю или распределить по соседям
  - Если нет (есть дети) → оставить (иначе потерять целую ветвь)

**Обоснование**:
- Узлы с 1-2 точками не имеют статистической значимости
- Могут быть артефактами кластеризации
- Но если у них есть дети, значит, они представляют реальную ветвь иерархии

### 3.3.3. Сжатие иерархии (удаление пустых уровней)

**Инструменты**: переиндексация `level_nodes`

**Детали реализации**:
После удаления узлов некоторые уровни могут стать пустыми.
```cpp
void compressLevels(HierarchyBuilder::Result& hierarchy) {
    // Найти максимальный непустой уровень
    int max_level = 0;
    for (int lvl = 1; lvl <= hierarchy.total_levels; ++lvl) {
        if (!hierarchy.level_nodes[lvl].empty()) {
            max_level = lvl;
        }
    }
    
    // Переиндексировать уровни
    std::vector<std::vector<NodeId>> new_level_nodes(max_level + 1);
    std::unordered_map<NodeId, int> node_new_level;
    
    // BFS от корней, присвоить новые уровни
    for (const auto& node_id : hierarchy.level_nodes[1]) {
        assignNewLevel(hierarchy, node_id, 1, new_level_nodes, node_new_level);
    }
    
    // Заменить level_nodes
    for (int lvl = 1; lvl <= max_level; ++lvl) {
        hierarchy.level_nodes[lvl] = std::move(new_level_nodes[lvl]);
    }
    hierarchy.total_levels = max_level;
    
    // Обновить level в NodeData
    for (auto& [node_id, node_data] : hierarchy.nodes) {
        node_data.level = node_new_level.at(node_id);
    }
}
```

**Обоснование**:
- Пустые уровни не несут информации, только усложняют граф
- Сжатие упрощает иерархию, делает её компактнее
- Необходимо обновить `level` в каждом узле

---

## 3.4. Сериализация финального графа

### 3.4.1. Формат хранения

**Инструменты**: бинарный I/O, HDF5 (опционально)

**Детали реализации**:

**Простой бинарный формат**:

Файл `boundary_graph.bin`:
```
Заголовок:
  magic: uint32 = 0xBADBOUND
  version: uint32 = 1
  n: uint32 (размерность)
  total_nodes: uint32
  total_levels: uint32

Массив узлов (total_nodes записей):
  Для каждого узла:
    node_id: 4×int32 (i, j, q1, q2, ...) - фиксированная длина 4
    level: uint32
    projection_axis: uint32
    orientation: char ('U' или 'L')
    domain_dims: uint32 (размерность домена d)
    domain_min: float[d]
    domain_max: float[d]
    approx_type: uint32 (enum)
    approx_params: сериализованные коэффициенты
    parent_id: 4×int32 (или -1)
    children_count: uint32
    children_ids: children_count × 4×int32

Массив контрольных точек (опционально, для отладки):
  Для каждого узла: индексы исходных точек
```

**HDF5 формат** (для больших данных):
- Группы по уровням: `/level/1/`, `/level/2/`, ...
- Datasets: `node_ids`, `domains`, `functions`
- Атрибуты: метаданные (n, total_nodes, etc.)

**Обоснование**:
- Бинарный формат прост, быстр, компактен
- HDF5 удобен для частичного чтения (например, только уровень 1)
- Выбор зависит от требований: если данные большие (>1 ГБ) → HDF5

### 3.4.2. Сериализация функций A

**Инструменты**: Eigen, собственные форматы

**Детали реализации**:

Для каждого типа аппроксимации:

1. **Полином**:
   - Степень p (uint32)
   - Коэффициенты: массив float размером C(p+n, n) (число мономов)
   - Порядок: лексикографический (x^p, x^{p-1}y, ...)

2. **B-сплайн**:
   - Степень k (uint32)
   - Количество узлов: m_knots
   - Узловая последовательность: float[m_knots]
   - Коэффициенты B-сплайна: float[m_coeffs × n_domain]

3. **RBF**:
   - Тип ядра: uint32 (0=гауссово, 1=мультиквадратичное, ...)
   - Количество центров: n_centers
   - Центры: float[n_centers × n_domain]
   - Коэффициенты: float[n_centers]
   - Параметр ε (float)

**Обоснование**:
- Каждый тип требует разной сериализации
- Форматы должны быть компактными и быстрыми для загрузки
- Возможность расширения (добавление новых типов) через versioning

### 3.4.3. Экспорт для алгоритма идентификации

**Инструменты**: C++ I/O, возможно JSON для метаданных

**Детали реализации**:

Алгоритм идентификации (Paper 2) требует:
- Доступ к функциям Aᵢq₁...qₛⱼₚ(x') для вычисления на шагах 1..n-1
- Возможность проверки неравенств: A(x') ≤ xₗ или A(x') ≥ xₗ
- Фильтрацию по индексам (i, j, q1, q2, ...)

**Экспорт в формат, удобный для идентификации**:

Файл `identification_data.bin`:
```
Заголовок:
  n: uint32
  projection_axes: uint32[n]  // l1, l2, ..., ln
  
Для каждого узла (в порядке обхода BFS):
  node_id: 4×int32
  level: uint32
  approx_type: uint32
  approx_data: переменная (см. 3.4.2)
```

**Интерфейсный класс**:
```cpp
class IdentificationAPI {
public:
    IdentificationAPI(const std::string& filename);
    
    // Загрузка графа
    void loadGraph();
    
    // Получить все узлы уровня level
    std::vector<NodeId> getNodesAtLevel(int level) const;
    
    // Вычислить A для узла в точке x'
    float evaluate(const NodeId& node_id, const Eigen::VectorXd& x_prime) const;
    
    // Проверить неравенство для шага алгоритма
    bool checkInequality(const NodeId& node_id,
                        const Eigen::VectorXd& x0,
                        int step,
                        bool positive) const;
    
private:
    std::unordered_map<NodeId, std::unique_ptr<ApproximationFunction>> functions;
    std::vector<int> projection_axes;
    // ... другие поля
};
```

**Обоснование**:
- Алгоритм идентификации должен быть быстрым (O(∑Nᵢ))
- Прямой доступ к функциям без лишних преобразований
- Формат оптимизирован для чтения, не для редактирования

---

## 3.5. Статистика и отчётность

### 3.5.1. Сбор статистики

**Инструменты**: C++ STL, возможно CSV экспорт

**Детали реализации**:

```cpp
struct PostprocessingStats {
    int initial_nodes;           // узлов до пост-обработки
    int final_nodes;             // узлов после
    int removed_parallel;        // удалено параллельных границ
    int merged_similar;          // объединено похожих
    int removed_sparse;          // удалено разреженных
    int inconsistent_pairs;      // пар с несогласованностью
    
    std::map<ApproximationType, int> type_distribution;
    std::vector<float> quality_scores;  // J для оставшихся узлов
    
    double total_time_ms;
    double merge_time_ms;
    double verify_time_ms;
    double serialize_time_ms;
};

PostprocessingStats collectPostprocessingStats(
    const HierarchyBuilder::Result& initial,
    const FinalBoundaryGraph& final,
    const std::vector<std::pair<NodeId, NodeId>>& inconsistent) {
    
    PostprocessingStats stats;
    stats.initial_nodes = initial.nodes.size();
    stats.final_nodes = final.nodes.size();
    stats.removed_parallel = stats.initial_nodes - stats.final_nodes;
    stats.inconsistent_pairs = inconsistent.size();
    
    // Распределение по типам
    for (const auto& [node_id, node_data] : final.nodes) {
        stats.type_distribution[node_data.approx_result->function->type]++;
        stats.quality_scores.push_back(
            node_data.approx_result->final_J
        );
    }
    
    return stats;
}
```

### 3.5.2. Генерация отчёта

**Инструменты**: std::ostream, fmt library (опционально)

**Детали реализации**:

```cpp
void generateReport(
    const PostprocessingStats& stats,
    std::ostream& out) {
    
    out << "=== Отчёт о пост-обработке (Шаг 3) ===\n\n";
    
    out << "1. Статистика графа:\n";
    out << "   Узлов до: " << stats.initial_nodes << "\n";
    out << "   Узлов после: " << stats.final_nodes << "\n";
    out << "   Удалено параллельных: " << stats.removed_parallel << "\n";
    out << "   Объединено похожих: " << stats.merged_similar << "\n";
    out << "   Удалено разреженных: " << stats.removed_sparse << "\n";
    out << "   Несогласованных пар: " << stats.inconsistent_pairs << "\n\n";
    
    out << "2. Распределение типов аппроксимации:\n";
    for (const auto& [type, count] : stats.type_distribution) {
        out << "   " << approximationTypeToString(type) << ": " << count << "\n";
    }
    
    if (!stats.quality_scores.empty()) {
        float mean_J = std::accumulate(
            stats.quality_scores.begin(),
            stats.quality_scores.end(), 0.0f
        ) / stats.quality_scores.size();
        out << "\n3. Качество аппроксимации:\n";
        out << "   Средний J: " << mean_J << "\n";
        out << "   Мин J: " << *std::min_element(stats.quality_scores.begin(), stats.quality_scores.end()) << "\n";
        out << "   Макс J: " << *std::max_element(stats.quality_scores.begin(), stats.quality_scores.end()) << "\n";
    }
    
    out << "\n4. Время выполнения:\n";
    out << "   Общее: " << stats.total_time_ms << " мс\n";
    out << "   Объединение: " << stats.merge_time_ms << " мс\n";
    out << "   Верификация: " << stats.verify_time_ms << " мс\n";
    out << "   Сериализация: " << stats.serialize_time_ms << " мс\n";
    
    out << "\n=== Конец отчёта ===\n";
}
```

**Обоснование**:
- Отчёт необходим для понимания эффективности пост-обработки
- Показывает, сколько границ удалено/объединено
- Помогает настроить пороги (tolerance для объединения, min_points)

---

## 3.6. Обработка несогласованностей

### 3.6.1. Стратегии исправления

Если проверка глобальной согласованности выявила пары (parent, child) с несогласованными A:

**Стратегия 1: Пересчёт дочернего узла** (предпочтительная)
- Вернуть узел `child` на Шаг 2 с увеличенными λ, μ
- Увеличить weight контрольных точек на границе
- Перестроить A_child

**Стратегия 2: Коррекция функции**
- Добавить константу к A_child: A'_child(x') = A_child(x') + δ
- где δ = A_parent(boundary) - A_child(boundary)
- Но это может нарушить другие свойства (J₁, J₃)

**Стратегия 3: Слияние узлов**
- Если несогласованность мала (< 0.01), объединить parent и child
- Построить новую функцию на объединённом множестве точек
- Удалить child, его детей перенести к parent

### 3.6.2. Алгоритм исправления

```cpp
void fixInconsistencies(
    HierarchyBuilder::Result& hierarchy,
    const std::vector<std::pair<NodeId, NodeId>>& inconsistent) {
    
    for (const auto& [parent_id, child_id] : inconsistent) {
        auto& parent = hierarchy.nodes.at(parent_id);
        auto& child = hierarchy.nodes.at(child_id);
        
        // Найти граничную точку
        Eigen::VectorXd boundary = findBoundaryPoint(
            parent.region.domain_bounds,
            child.region.domain_bounds
        );
        
        float A_parent = parent.approx_result->function->evaluate(boundary);
        float A_child = child.approx_result->function->evaluate(boundary);
        float delta = A_parent - A_child;
        
        if (std::abs(delta) < 0.01f) {
            // Малое расхождение → объединить
            mergeNodes(hierarchy, parent_id, child_id);
        } else if (child.approx_result->stats.iterations < 10) {
            // Мало итераций → вероятно, не сошлось, пересчитать
            // Пометить child для перерасчёта на Шаге 2
            child.approx_result->verification.continuity_ok = false;
            child.approx_result->verification.is_valid = false;
        } else {
            // Большое расхождение, но много итераций → сложный случай
            // Попробовать увеличить λ, μ и пересчитать
            child.approx_result->function->lambda *= 2.0f;
            child.approx_result->function->mu *= 2.0f;
            // Вернуть на Шаг 2 (внешний цикл)
        }
    }
}
```

**Обоснование**:
- Небольшие расхождения можно исправить слиянием
- Если не сошлось, дать второй шанс с другими параметрами
- Большие расхождения после многих итераций - признак плохой модели, возможно, нужно изменить тип аппроксимации

---

## 3.7. Финальная валидация графа

### 3.7.1. Полная проверка топологии

**Инструменты**: рекурсивный обход, Eigen

**Детали реализации**:

```cpp
bool validateFinalGraph(const FinalBoundaryGraph& graph) {
    // 1. Проверить, что все узлы имеют валидные функции
    for (const auto& [node_id, node_data] : graph.nodes) {
        if (!node_data.hasFunction()) {
            std::cerr << "Node " << toString(node_id) << " has no function\n";
            return false;
        }
        if (!node_data.approx_result->verification.is_valid) {
            std::cerr << "Node " << toString(node_id) << " has invalid function\n";
            return false;
        }
    }
    
    // 2. Проверить иерархическую вложенность доменов
    for (const auto& [node_id, node_data] : graph.nodes) {
        if (node_data.parent_id != NodeId()) {
            const auto& parent = graph.nodes.at(node_data.parent_id);
            if (!isDomainSubset(node_data.region, parent.region)) {
                std::cerr << "Node " << toString(node_id)
                          << " domain not subset of parent\n";
                return false;
            }
        }
    }
    
    // 3. Проверить непрерывность на всех границах (как в 3.2.4)
    // ... для всех пар родитель-ребёнок
    
    // 4. Проверить, что нет изолированных узлов (без родителя и без детей)
    // кроме корней (уровень 1)
    for (const auto& [node_id, node_data] : graph.nodes) {
        if (node_data.level > 1 && node_data.parent_id == NodeId()) {
            std::cerr << "Orphan node: " << toString(node_id) << "\n";
            return false;
        }
        if (node_data.children_ids.empty() && node_data.level < graph.total_levels) {
            // Лист не на последнем уровне - возможно, ошибка
            // Но не обязательно: некоторые ветви могут заканчиваться раньше
        }
    }
    
    return true;
}
```

**Обоснование**:
- Финальная валидация гарантирует, что граф готов к использованию
- Проверяются все критические свойства
- Ошибки должны быть исправлены перед сериализацией

### 3.7.2. Проверка соответствия модели (Paper 1)

**Инструменты**: математические проверки

**Детали реализации**:

Проверить теоремы из Paper 1:

**Теорема 1**: Существует одна и только одна неограниченная область.
- Найти узлы, у которых домен Ω неограничен (хотя бы одна координата без границ)
- Должен быть ровно один такой узел на уровне 1 (внешняя область)
- Если больше → ошибка кластеризации

**Теорема 2**: Все области кроме одной компактны.
- Проверить, что все домены Ω ограничены (все координаты имеют min и max)
- Если какой-то домен неограничен (кроме ожидаемого внешнего) → ошибка

**Обоснование**:
- Теоремы - фундаментальные свойства модели
- Их нарушение означает фундаментальную ошибку в Шаге 1 или 2
- Должны проверяться перед использованием графа

---

## 3.8. Производительность и оптимизация

### 3.8.1. Сложность операций

- **Удаление параллельных границ**: O(N × m_avg × d), где N - число узлов, m_avg - среднее число точек в узле, d - размерность домена
  - Вычисление градиента: O(m_avg × K) для RBF, где K - число центров
  - Для полиномов: аналитически, O(1)

- **Проверка согласованности**: O(N × N_grid × d), где N_grid - число точек на границе (обычно 10-100)
  - Для каждой пары родитель-ребёнок: вычислить A в нескольких точках

- **Объединение похожих**: O(N² × N_grid) в худшем случае, но N обычно мало (<100)
  - Можно оптимизировать через кластеризацию функций

- **Сериализация**: O(N × (размер функции + размер домена))
  - Обычно < 100 МБ для N=100

### 3.8.2. Параллелизм

**Инструменты**: OpenMP

**Детали реализации**:

```cpp
FinalBoundaryGraph postprocessParallel(
    const HierarchyBuilder::Result& hierarchy,
    const PostprocessConfig& config) {
    
    FinalBoundaryGraph final_graph;
    std::vector<std::pair<NodeId, NodeId>> inconsistent;
    
    // 1. Удаление параллельных - можно параллелить по узлам
    #pragma omp parallel
    {
        std::vector<NodeId> to_remove_private;
        
        #pragma omp for nowait
        for (const auto& [node_id, node_data] : hierarchy.nodes) {
            if (node_data.level >= 2 && isParallelToAxes(node_data)) {
                to_remove_private.push_back(node_id);
            }
        }
        
        #pragma omp critical
        {
            // Добавить к общему списку
            // Удалить (с осторожностью, нужно синхронизировать структуры)
        }
    }
    
    // 2. Проверка согласованности - параллельно по родительским узлам
    #pragma omp parallel for
    for (size_t idx = 0; idx < hierarchy.nodes.size(); ++idx) {
        const auto& [node_id, node_data] = hierarchy.nodes[idx];
        if (node_data.parent_id != NodeId()) {
            // Проверить согласованность с родителем
            // ...
        }
    }
    
    // 3. Объединение похожих - сложнее из-за модификаций графа
    // Лучше последовательно или с использованием lock-free структур
    
    return final_graph;
}
```

**Обоснование**:
- Удаление параллельных и проверка согласованности независимы для разных узлов
- Объединение похожих требует модификации графа, сложнее параллелить
- OpenMP достаточно, N обычно невелико

---

## 3.9. Обработка ошибок

### 3.9.1. Некорректные функции

Если функция A не прошла верификацию на Шаге 2, но попытка исправить не удалась:
- **Вариант 1**: использовать упрощённую аппроксимацию (полином низкой степени)
- **Вариант 2**: исключить узел из графа (если он не критичен)
- **Вариант 3**: пометить как "недоверенный" и использовать в идентификации с осторожностью

### 3.9.2. Циклические зависимости

При удалении узлов и переподключении детей возможны циклы в графе (хотя маловероятно):
- Проверить после всех операций: DFS от каждого узла, нет возврата к уже посещённым
- Если цикл найден → разорвать (удалить одно из рёбер)

### 3.9.3. Потеря данных

При объединении узлов:
- Контрольные_points объединяются
- Нужно сохранить все исходные точки (для возможного перерасчёта)
- Сериализовать объединённый набор точек

---

## 3.10. Критерии приёмки Шага 3

### 3.10.1. Функциональные

- [ ] Все параллельные границы (уровень ≥2) удалены
- [ ] Все узлы имеют валидные функции (из Шага 2)
- [ ] Глобальная согласованность: для всех пар родитель-ребёнок |A_parent - A_child| < ε на границе
- [ ] Теоремы 1 и 2 модели выполнены (ровно одна неограниченная область, остальные компактны)
- [ ] Нет изолированных узлов (кроме корней)
- [ ] Нет циклов в графе

### 3.10.2. Производительность

- [ ] Время пост-обработки: < 10% от времени Шага 2
- [ ] Удалено параллельных границ: > 20% (ожидаемо для n ≥ 3)
- [ ] Объединено похожих узлов: < 10% (не должно быть слишком много)
- [ ] Размер сериализованного графа: < 500 МБ для 100 узлов

### 3.10.3. Качество кода

- [ ] Покрытие unit-тестами: >70%
- [ ] Нет утечек памяти
- [ ] Обработка всех ожидаемых ошибок
- [ ] Логирование ключевых событий

### 3.10.4. Документация

- [ ] Doxygen для всех публичных классов/функций Шага 3
- [ ] Пример использования в `examples/step3_postprocessing.cpp`
- [ ] Отчёт о пост-обработке (статистика, время, количество удалённых)

---

## 3.11. Интеграция с алгоритмом идентификации (Шаг 4)

### 3.11.1. Формат данных для идентификации

**Инструменты**: бинарный формат, интерфейсный класс

**Детали реализации**:

Файл `final_graph.bin` содержит:
- Заголовок: n, total_nodes, total_levels, projection_axes
- Массив узлов с:
  - NodeId (i, j, q1, q2, ...)
  - Уровень
  - Тип аппроксимации и параметры
  - Домен Ω (мин/макс)
- Массив контрольных точек (опционально, для отладки)

**Класс IdentificationDataLoader**:
```cpp
class IdentificationDataLoader {
public:
    IdentificationDataLoader(const std::string& filename);
    
    // Загрузить граф
    void load();
    
    // Получить все узлы уровня s
    std::vector<NodeId> getNodesAtLevel(int s) const;
    
    // Вычислить A(x') для узла
    float evaluate(const NodeId& node_id, const Eigen::VectorXd& x_prime) const;
    
    // Проверить неравенство для шага алгоритма 1
    // (аналогично Paper 2, Шаги 1..n-1)
    bool checkInequality(const NodeId& node_id,
                        const Eigen::VectorXd& x0,
                        int step,
                        bool positive) const;
    
    // Получить проекцию x0 вдоль оси l
    Eigen::VectorXd project(const Eigen::VectorXd& x0, int axis) const;
    
private:
    int n_;
    std::vector<int> projection_axes_;
    std::unordered_map<NodeId, std::unique_ptr<ApproximationFunction>> functions_;
    std::unordered_map<NodeId, Domain> domains_;
    // ... кэши и т.д.
};
```

### 3.11.2. Проверка совместимости

**Инструменты**: unit-тесты

**Детали реализации**:
- Загрузить финальный граф
- Сгенерировать случайные точки x₀ в Eₙ
- Для каждой точки выполнить упрощённый алгоритм идентификации
- Проверить, что возвращается корректный номер области (существует в графе)
- Особое внимание: точки на границах (должны возвращать обе области)

**Обоснование**:
- Шаг 3 должен подготовить данные, пригодные для идентификации
- Тест гарантирует, что сериализация/десериализация корректны
- Проверяет, что функции A работают как ожидается

---

## 3.12. Документация и отчётность

### 3.12.1. Технический отчёт по Шагу 3

**Содержание**:
1. Введение: цели пост-обработки
2. Алгоритм удаления параллельных границ (с доказательством корректности)
3. Алгоритм проверки глобальной согласованности
4. Стратегии упрощения графа (объединение, удаление)
5. Формат сериализации (бинарный, HDF5)
6. Статистика: сколько границ удалено/объединено, влияние на размер
7. Производительность: время пост-обработки относительно Шага 2
8. Примеры: визуализация графа до и после
9. Ограничения и будущая работа

### 3.12.2. Руководство пользователя

**Разделы**:
- Запуск пост-обработки: команда, параметры
- Интерпретация отчёта: какие числа нормальны
- Настройка порогов (tolerance для объединения, min_points)
- Устранение неполадок: частые ошибки и решения

### 3.12.3. API документация (Doxygen)

```cpp
/**
 * @brief Выполняет пост-обработку иерархического графа границ
 * @param hierarchy Входной граф с аппроксимациями (результат Шага 2)
 * @param config Конфигурация пост-обработки
 * @return Финальный граф, готовый к использованию
 * @throws PostprocessingError При критических ошибках
 *
 * Алгоритм:
 * 1. Удаляет границы, параллельные осям проекций
 * 2. Проверяет глобальную согласованность функций A
 * 3. Упрощает граф (объединение похожих узлов, удаление разреженных)
 * 4. Сериализует результат
 *
 * @see step2_approximation, IdentificationDataLoader
 */
FinalBoundaryGraph postprocessGraph(
    const HierarchyBuilder::Result& hierarchy,
    const PostprocessConfig& config = PostprocessConfig());
```

---

## Заключение

Детализированный план Шага 3 обеспечивает:

1. **Упрощение графа**: удаление избыточных параллельных границ согласно модели Paper 1
2. **Глобальную согласованность**: проверка непрерывности функций на границах доменов
3. **Стабильность**: обработка ошибок, исправление несогласованностей
4. **Интеграцию**: сериализация в формате, готовом для алгоритма идентификации (Шаг 4)
5. **Мониторинг**: подробная статистика и отчётность

**Ключевые отличия от Шагов 1-2**:
- Шаг 1: построение структуры (иерархия)
- Шаг 2: построение функций (аппроксимация)
- Шаг 3: оптимизация и финализация графа (удаление лишнего, проверка целостности)

**Риски и их минимизация**:
- **Удаление нужных границ**: консервативные пороги, ручная проверка в отчёте
- **Нарушение согласованности**: автоматическое исправление, возврат на Шаг 2
- **Потеря производительности**: параллелизм по узлам, оптимизированные алгоритмы
- **Некорректная сериализация**: валидация перед записью, checksums

План готов к реализации в режиме Code.