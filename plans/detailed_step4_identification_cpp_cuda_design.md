# Детализированный подплан: Шаг 4 - АЛГОРИТМ ИДЕНТИФИКАЦИИ ОБЛАСТЕЙ (C++/CUDA)

## Обзор

Шаг 4 реализует **Алгоритм 1** из Paper 2 (Zykin & Zykin 2021) - алгоритм определения области Θᵢ, которой принадлежит точка x₀ в многомерном пространстве Eₙ. Алгоритм использует иерархический граф границ с аппроксимирующими функциями Aᵢq₁...qₛⱼₚ(x'), построенный на Шагах 1-3.

**Вход**:
- Финальный граф `FinalBoundaryGraph` из Шага 3
- Точка x₀ ∈ Eₙ (координаты объекта для диагностики)
- Параметры: погрешность (если нужна обработка граничных точек)

**Выход**:
- Номер области i (или несколько i, если x₀ на границе)
- Дополнительно: расстояние до границ, мера принадлежности

---

## 4.1. Математическая основа

### 4.1.1. Постановка задачи

Дана точка x₀ = (x₀₁, x₀₂, ..., x₀ₙ) ∈ Eₙ.
Требуется найти такой индекс i, что x₀ ∈ Θᵢ.

Согласно модели (Paper 1, Свойство 2):
```
Θᵢ ∩ Θⱼ = Υᵢⱼ
```
где Υᵢⱼ - граница размерности n-1, n-2, ..., 0.

Границы задаются иерархически через проекции:
```
x_{l_s} = A_{q1...qs}^{ijp}(x''), x'' ∈ Ω_{q1...qs}^{ij}
```

### 4.1.2. Алгоритм 1 (Paper 2) - краткое описание

Алгоритм последовательно проверяет неравенства на каждом уровне иерархии:

**Шаг 1** (уровень 1, границы размерности n-1):
```
Для всех троек (i, j, q1):
    Проверить: A_{q1}^{ij1}(x') ≤ x_{0l1} ≤ A_{q1}^{ij0}(x')
    где x' = W_{l1}x₀ (проекция без координаты l1)
    p=1 - нижняя граница, p=0 - верхняя
Удалить тройки, для которых неравенство не выполнено.
```

**Шаг 2** (уровень 2, границы размерности n-2):
```
Для оставшихся троек (i, j, q1):
    Рассмотреть дочерние границы (i, j, q1, q2)
    Проверить: A_{q1q2}^{ij1}(x'') ≤ x_{0l2} ≤ A_{q1q2}^{ij0}(x'')
    где x'' = W_{l2}W_{l1}x₀
Удалить те, где неравенство не выполнено.
```

**...**

**Шаг n-1** (уровень n-1, границы размерности 1):
```
Проверить неравенства для A_{q1...q_{n-1}}^{ijp}(x^{(n-1)})
```

**Шаг n** (финальный):
```
Для оставшихся троек (i, j, q1):
    Построить последовательность a_{q1s}^{isjs} = A_{q1s}^{isjs}(x^{(n-1)}) - x_{0ln}
    
    Если все a > 0 или все a < 0 → решение: i₀ (неограниченная область)
    Если есть a > 0 и a < 0 → выбрать i_s такие, что i_s = j_p
    Если есть a = 0 → точки на границе, решения i и j
```

### 4.1.3. Теорема корректности (Paper 2, Теорема 3)

**Теорема**: Номер области i будет решением алгоритма тогда и только тогда, когда x₀ ∈ Θᵢ.

**Доказательство** (идея):
- **Достаточность**: если x₀ ∈ Θᵢ, то на каждом шаге останутся тройки, соответствующие границам этой области, и на последнем шаге будет выбран i.
- **Необходимость**: если алгоритм вернул i, то x₀ ∈ Θᵢ (противоположное приводит к противоречию с топологическими свойствами).

**Интерпретация для реализации**:
- Алгоритм гарантирует корректность при условии, что граф границ корректен (все свойства модели выполнены)
- Требуется точное вычисление A(x') (без погрешностей аппроксимации)
- Обработка граничных точек (a=0) должна возвращать обе области

---

## 4.2. Структуры данных для идентификации

### 4.2.1. Упрощённый граф для идентификации

**Инструменты**: C++ STL, кэширование

**Детали реализации**:

Для быстрого доступа в алгоритме нужны:
- Поиск дочерних границ по троекратной индексации (i, j, q1, q2, ...)
- Быстрое вычисление A(x') для заданного узла и проекции
- Доступ по уровню (все узлы уровня s)

**Структура**:
```cpp
struct IdentificationGraph {
    // Основные данные
    std::unordered_map<NodeId, std::unique_ptr<ApproximationFunction>> functions;
    std::unordered_map<NodeId, std::vector<NodeId>> children;  // дети по индексам
    std::unordered_map<NodeId, int> level;                    // уровень узла
    std::vector<int> projection_axes;                         // [l1, l2, ..., ln]
    
    // Индексация для быстрого поиска
    std::unordered_map<std::tuple<int, int, int>, NodeId> level1_index;  // (i, j, q1) → node_id
    std::unordered_map<std::tuple<int, int, int, int>, NodeId> level2_index;  // (i, j, q1, q2)
    // ... аналогично для других уровней
    
    // Кэш вычисленных значений A(x') (опционально)
    mutable std::unordered_map<std::tuple<NodeId, size_t>, float> evaluation_cache;
};
```

**Обоснование**:
- `unordered_map` обеспечивает O(1) поиск по составному ключу
- Отдельные индексы по уровням ускоряют доступ на каждом шаге алгоритма
- Кэш evaluations избегает повторных вычислений (если одни и те же x' встречаются)

### 4.2.2. Загрузка из финального графа

**Инструменты**: десериализация, преобразование структур

**Детали реализации**:
```cpp
IdentificationGraph buildIdentificationGraph(
    const FinalBoundaryGraph& final_graph) {
    
    IdentificationGraph graph;
    graph.projection_axes = final_graph.projection_axes;
    
    for (const auto& [node_id, node_data] : final_graph.nodes) {
        // Копировать функцию
        graph.functions[node_id] = cloneFunction(node_data.approx_result->function);
        graph.children[node_id] = node_data.children_ids;
        graph.level[node_id] = node_data.level;
        
        // Индексация по уровням
        if (node_data.level == 1) {
            // NodeId = (i, j, q1) или (i, j, q1) с ориентацией
            // Нужно извлечь (i, j, q1)
            auto [i, j, q1] = extractIndices(node_id);
            graph.level1_index[{i, j, q1}] = node_id;
        } else if (node_data.level == 2) {
            auto [i, j, q1, q2] = extractIndices(node_id);
            graph.level2_index[{i, j, q1, q2}] = node_id;
        }
        // ... для других уровней
    }
    
    return graph;
}
```

**Обоснование**:
- Преобразование из общего графа в специализированный для идентификации
- Создание индексов ускоряет поиск на каждом шаге алгоритма
- Клонирование функций обеспечивает независимость (если нужно модифицировать)

---

## 4.3. Реализация Алгоритма 1

### 4.3.1. Основная функция

**Инструменты**: C++ STL, Eigen

**Детали реализации**:

```cpp
std::vector<int> identifyAreas(
    const IdentificationGraph& graph,
    const Eigen::VectorXd& x0,
    const IdentificationConfig& config) {
    
    int n = x0.size();
    std::vector<NodeId> current_nodes = getAllLevel1Nodes(graph);
    
    // Шаг 1: фильтрация по уровню 1
    current_nodes = filterByInequality(
        graph, x0, current_nodes, level=1
    );
    
    // Последующие шаги
    for (int level = 2; level <= graph.projection_axes.size(); ++level) {
        std::vector<NodeId> next_nodes;
        
        for (const auto& node_id : current_nodes) {
            // Получить детей этого узла
            const auto& children = graph.children.at(node_id);
            
            // Группировать детей по (i, j) (без q_s)
            std::unordered_map<std::pair<int, int>, std::vector<NodeId>> groups;
            for (const auto& child_id : children) {
                auto [i, j, q1, q2, qs] = extractIndices(child_id);
                groups[{i, j}].push_back(child_id);
            }
            
            // Для каждой группы проверить неравенство
            for (const auto& [ij, group] : groups) {
                // Найти min A для p=1 (нижняя граница)
                // и max A для p=0 (верхняя граница)
                float A_min = std::numeric_limits<float>::max();
                float A_max = -std::numeric_limits<float>::max();
                
                for (const auto& child_id : group) {
                    // Вычислить проекцию x' для этого уровня
                    Eigen::VectorXd x_proj = projectX0(graph, x0, level);
                    float A_val = evaluateFunction(graph, child_id, x_proj);
                    
                    auto [i, j, q1, q2, qs, p] = extractIndicesWithP(child_id);
                    if (p == 1) {  // нижняя граница
                        A_min = std::min(A_min, A_val);
                    } else {  // p == 0, верхняя
                        A_max = std::max(A_max, A_val);
                    }
                }
                
                // Проверить неравенство: A_min ≤ x_{0l_s} ≤ A_max
                int axis = graph.projection_axes[level-1];
                float x_coord = x0(axis);
                
                if (A_min <= x_coord + 1e-6f && x_coord - 1e-6f <= A_max) {
                    // Все дети группы проходят фильтр
                    // Добавить всех детей? Или только группу?
                    // Согласно алгоритму: оставить группу (i,j,q1,...,q_{s-1})
                    // То есть всех детей этого родителя с теми же (i,j,q1,...,q_{s-1})
                    next_nodes.insert(next_nodes.end(), group.begin(), group.end());
                }
            }
        }
        
        current_nodes = next_nodes;
        if (current_nodes.empty()) {
            break;  // нет подходящих границ
        }
    }
    
    // Шаг n: анализ последовательности a
    std::vector<int> areas = analyzeFinalSequence(graph, x0, current_nodes);
    
    return areas;
}
```

**Обоснование**:
- `filterByInequality()` реализует проверку A(x') ≤ x₀ₗ ≤ A(x') для всех узлов уровня
- `projectX0()` вычисляет Wₗ...Wₗ₁x₀ (проекция вдоль первых level осей)
- `evaluateFunction()` вызывает A(x') для заданного узла
- `analyzeFinalSequence()` реализует логику выбора области (все положительные/отрицательные или пересечение)

### 4.3.2. Фильтрация по неравенству

**Инструменты**: Eigen, параллельный цикл OpenMP

**Детали реализации**:

```cpp
std::vector<NodeId> filterByInequality(
    const IdentificationGraph& graph,
    const Eigen::VectorXd& x0,
    const std::vector<NodeId>& nodes,
    int level) {
    
    std::vector<NodeId> filtered;
    int axis = graph.projection_axes[level-1];
    float x_coord = x0(axis);
    
    // Проекция x0 для этого уровня
    Eigen::VectorXd x_proj = projectX0(graph, x0, level);
    
    #pragma omp parallel
    {
        std::vector<NodeId> private_filtered;
        
        #pragma omp for nowait
        for (size_t i = 0; i < nodes.size(); ++i) {
            const NodeId& node_id = nodes[i];
            float A_val = evaluateFunction(graph, node_id, x_proj);
            
            // Определить p из node_id (последний элемент)
            auto indices = extractIndices(node_id);
            int p = std::get<3>(indices);  // предполагаем формат (i,j,q1,p) для уровня 1
            
            bool passes = false;
            if (p == 1) {  // нижняя граница: A ≤ x
                passes = (A_val <= x_coord + 1e-6f);
            } else {  // p == 0, верхняя: A ≥ x
                passes = (A_val >= x_coord - 1e-6f);
            }
            
            if (passes) {
                private_filtered.push_back(node_id);
            }
        }
        
        #pragma omp critical
        {
            filtered.insert(filtered.end(), private_filtered.begin(), private_filtered.end());
        }
    }
    
    return filtered;
}
```

**Обоснование**:
- Параллелизм по узлам уровня (независимые вычисления)
- Точка x_proj одинакова для всех узлов уровня, вычисляется один раз
- Допуск 1e-6 для численной устойчивости (аппроксимация неидеальна)

### 4.3.3. Проекция x₀ вдоль осей

**Инструменты**: Eigen

**Детали реализации**:

```cpp
Eigen::VectorXd projectX0(
    const IdentificationGraph& graph,
    const Eigen::VectorXd& x0,
    int level) const {
    
    // Проекция вдоль первых (level-1) осей
    // W_{l_{level-1}} ... W_{l1} x0
    
    Eigen::VectorXd result = x0;
    const auto& axes = graph.projection_axes;
    
    for (int s = 0; s < level-1; ++s) {
        int axis = axes[s];
        // Удалить координату axis из result
        // Но проще: сразу вычислить нужные координаты
    }
    
    // Вместо удаления: взять только оставшиеся координаты
    int n_domain = x0.size() - (level - 1);
    Eigen::VectorXd proj(n_domain);
    
    std::vector<bool> keep(x0.size(), true);
    for (int s = 0; s < level-1; ++s) {
        keep[axes[s]] = false;
    }
    
    int idx = 0;
    for (int i = 0; i < x0.size(); ++i) {
        if (keep[i]) {
            proj(idx++) = x0(i);
        }
    }
    
    return proj;
}
```

**Обоснование**:
- Проекция Wₗ удаляет одну координату
- После level-1 проекций остаётся n-(level-1) координат
- Простая реализация через маску keep

### 4.3.4. Финальный анализ последовательности

**Инструменты**: C++ STL, Eigen

**Детали реализации**:

```cpp
std::vector<int> analyzeFinalSequence(
    const IdentificationGraph& graph,
    const Eigen::VectorXd& x0,
    const std::vector<NodeId>& nodes) {
    
    // Для каждого узла вычислить a = A(x^{(n-1)}) - x_{0ln}
    std::vector<std::tuple<float, int, int>> sequence;  // (a, i, j)
    
    int last_axis = graph.projection_axes.back();
    float x_last = x0(last_axis);
    
    // Проекция для последнего уровня
    Eigen::VectorXd x_proj = projectX0(graph, x0, graph.projection_axes.size());
    
    for (const auto& node_id : nodes) {
        float A_val = evaluateFunction(graph, node_id, x_proj);
        float a = A_val - x_last;
        
        auto [i, j, q1] = extractIndices(node_id);  // для уровня 1
        sequence.emplace_back(a, i, j);
    }
    
    // Сортировка по a
    std::sort(sequence.begin(), sequence.end(),
              [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
    
    // Анализ
    std::vector<int> areas;
    
    // Проверить, есть ли нули (граничные точки)
    bool has_positive = false, has_negative = false, has_zero = false;
    for (const auto& [a, i, j] : sequence) {
        if (std::abs(a) < 1e-6f) has_zero = true;
        else if (a > 0) has_positive = true;
        else has_negative = true;
    }
    
    if (has_zero) {
        // Точка на границе: вернуть все i и j, где a ≈ 0
        for (const auto& [a, i, j] : sequence) {
            if (std::abs(a) < 1e-6f) {
                areas.push_back(i);
                areas.push_back(j);
            }
        }
        // Удалить дубликаты
        std::sort(areas.begin(), areas.end());
        areas.erase(std::unique(areas.begin(), areas.end()), areas.end());
    } else if (!has_positive) {
        // Все a < 0 → неограниченная область (внешняя)
        // Найти i такой, что все j соответствуют внешней области
        // Обычно это i₀ из Теоремы 1
        areas.push_back(findUnboundedArea(graph, sequence));
    } else if (!has_negative) {
        // Все a > 0 → аналогично
        areas.push_back(findUnboundedArea(graph, sequence));
    } else {
        // Есть и положительные и отрицательные
        // Найти пары i_s, j_p такие, что i_s = j_p
        std::set<int> I_pos, J_neg;
        for (const auto& [a, i, j] : sequence) {
            if (a > 0) I_pos.insert(i);
            else J_neg.insert(j);
        }
        
        // Пересечение I_pos ∩ J_neg
        std::vector<int> intersection;
        for (int i : I_pos) {
            if (J_neg.count(i)) {
                intersection.push_back(i);
            }
        }
        
        // Должно быть ровно одно пересечение (Свойство 3)
        if (intersection.size() == 1) {
            areas.push_back(intersection[0]);
        } else {
            // Ошибка: нарушение топологии
            if (config.strict_mode) {
                throw IdentificationError("Multiple intersections in final sequence");
            } else {
                // Вернуть все из пересечения или наиболее вероятное
                areas = intersection;
            }
        }
    }
    
    return areas;
}
```

**Обоснование**:
- Логика полностью соответствует Алгоритму 1 из Paper 2
- Обработка граничных точек (a=0) возвращает обе области
- Обработка ошибок: strict_mode vs tolerant_mode
- `findUnboundedArea()` определяет внешнюю область i₀ (обычно это максимальный/минимальный i)

### 4.3.5. Поиск неограниченной области

**Инструменты**: поиск по графу

**Детали реализации**:

```cpp
int findUnboundedArea(
    const IdentificationGraph& graph,
    const std::vector<std::tuple<float, int, int>>& sequence) {
    
    // Неограниченная область - та, у которой домен Ω неограничен
    // В практике: область с максимальным/минимальным средним значением x_{l1}
    
    // Или: из последовательности: если все a < 0, то i такой, что j - внешние
    // Обычно i₀ - это область с наибольшими значениями x_{l1}
    
    std::set<int> all_i, all_j;
    for (const auto& [a, i, j] : sequence) {
        all_i.insert(i);
        all_j.insert(j);
    }
    
    // Найти i ∈ all_i, которого нет в all_j (или наоборот)
    for (int i : all_i) {
        if (!all_j.count(i)) {
            return i;  // это внешняя область
        }
    }
    
    // Если все i есть в j, взять максимальный i (по соглашению)
    return *std::max_element(all_i.begin(), all_i.end());
}
```

**Обоснование**:
- Внешняя область i₀ (Теорема 1) имеет свойство: для неё нет соседей с большими значениями x_{l1}
- Поэтому i₀ ∈ all_i, но i₀ ∉ all_j (если j - нижние области)
- Если не удаётся определить, берём max(i) как эвристику

---

## 4.4. Оптимизации производительности

### 4.4.1. Кэширование вычислений

**Инструменты**: std::unordered_map, хэширование

**Детали реализации**:

```cpp
class CachedIdentificationGraph : public IdentificationGraph {
    mutable std::unordered_map<
        std::tuple<NodeId, size_t, Eigen::VectorXd::Index>,  // (node_id, level, hash(x_proj))
        float> eval_cache;
    
    float evaluateFunction(
        const IdentificationGraph& graph,
        const NodeId& node_id,
        const Eigen::VectorXd& x_proj) const override {
        
        // Хэш x_proj (для float нужно аккуратно)
        size_t hash = computeHash(x_proj);
        auto key = std::make_tuple(node_id, getLevel(node_id), hash);
        
        auto it = eval_cache.find(key);
        if (it != eval_cache.end()) {
            return it->second;
        }
        
        float result = graph.functions.at(node_id)->evaluate(x_proj);
        eval_cache[key] = result;
        return result;
    }
    
private:
    size_t computeHash(const Eigen::VectorXd& v) const {
        // Простой хэш: битовое XOR с масштабированием
        const float* data = v.data();
        size_t hash = v.size();
        for (int i = 0; i < v.size(); ++i) {
            hash ^= std::hash<float>{}(data[i] * 1000 + 12345);
        }
        return hash;
    }
};
```

**Обоснование**:
- На каждом шаге алгоритма одни и те же x_proj могут использоваться для разных узлов
- Кэш уменьшает количество вычислений A(x') в 2-3×
- Память: O(N × N_grid), где N_grid - число уникальных проекций (обычно мало)

### 4.4.2. Параллелизм для множественных x₀

**Инструменты**: OpenMP, TBB

**Детали реализации**:

Если нужно идентифицировать много точек (например, весь набор данных):

```cpp
std::vector<std::vector<int>> identifyBatch(
    const IdentificationGraph& graph,
    const std::vector<Eigen::VectorXd>& x0_batch) {
    
    std::vector<std::vector<int>> results(x0_batch.size());
    
    #pragma omp parallel for
    for (size_t i = 0; i < x0_batch.size(); ++i) {
        results[i] = identifyAreas(graph, x0_batch[i]);
    }
    
    return results;
}
```

**Обоснование**:
- Разные x₀ независимы → идеальный параллелизм
- OpenMP автоматически распределяет итерации
- Для больших batch (10⁴-10⁵ точек) ускорение ~число ядер

### 4.4.3. GPU ускорение (опционально)

**Инструменты**: CUDA, Thrust

**Детали реализации**:

Для очень больших batch:
- Копировать все x₀ на GPU
- Параллельно для каждого x₀ выполнять алгоритм (один поток на точку)
- Проблема: ветвление (разные пути для разных x₀)
- Решение: использовать warp-синхронность или отдельные kernel для каждого шага

**Обоснование**:
- GPU ускорение оправдано только для batch > 10⁴
- Алгоритм имеет ветвления, что снижает эффективность на GPU
- Рекомендуется сначала оптимизировать CPU-версию, затем портировать на GPU при необходимости

---

## 4.5. Обработка граничных точек и погрешностей

### 4.5.1. Погрешность Δᵢⱼ в идентификации

**Инструменты**: случайные возмущения, статистика

**Детали реализации**:

Если x₀ близко к границе (|a| < ε), результат может быть нестабильным из-за:
- Погрешности аппроксимации A(x')
- Погрешности входных данных x₀
- Погрешности Δᵢⱼ

**Стратегии**:

1. **Строгий режим** (`strict_mode = true`):
   - Точка считается на границе, если |a| < ε₁ (например, 1e-6)
   - Возвращаются обе области
   - Если ε₁ < |a| < ε₂, выбрасывается исключение (неоднозначность)

2. **Терпимый режим** (`strict_mode = false`):
   - Если |a| < ε₂ (например, 1e-3), возвращаются обе области
   - Если ε₂ < |a| < ε₃ (например, 1e-2), возвращается область с большей уверенностью (меньшее |a|)
   - Если |a| > ε₃, однозначная область

3. **Вероятностный режим**:
   - Оценить вероятность принадлежности каждой области
   - На основе расстояния до границ и погрешности Δᵢⱼ
   - Вернуть область с максимальной вероятностью или все с вероятностями

### 4.5.2. Учёт погрешности Δᵢⱼ

**Инструменты**: случайные выборки, Монте-Карло

**Детали реализации**:

Δᵢⱼ задаёт область неопределённости границы. Для учёта:

1. **Сэмплирование**:
   - Сгенерировать K случайных точек на границе Υᵢⱼ с учётом Δᵢⱼ
   - Для каждой сэмплированной границы выполнить идентификацию
   - Агрегировать результаты: частота областей

2. **Аналитическая оценка**:
   - Если Δᵢⱼ - шар радиуса r, то погрешность A(x') ≈ r · |∇A|
   - Добавить поправку к a: a' = a ± r·max|∇A|
   - Пересмотреть неравенства с учётом a'

**Обоснование**:
- Погрешность Δᵢⱼ важна для оценки уверенности идентификации
- В критических приложениях (медицина) нужна вероятностная интерпретация
- Монте-Карло даёт распределение, но требует K× вычислений (K=100-1000)

---

## 4.6. Верификация алгоритма идентификации

### 4.6.1. Unit-тесты

**Инструменты**: Google Test

**Детали реализации**:

```cpp
TEST(IdentificationTest, Simple2D) {
    // Создать простой граф: 3 области в 2D
    IdentificationGraph graph = createSimple2DGraph();
    
    // Точка в центре области 1
    Eigen::VectorXd x0(2);
    x0 << 1.0f, 1.0f;
    
    auto areas = identifyAreas(graph, x0);
    ASSERT_EQ(areas.size(), 1);
    EXPECT_EQ(areas[0], 1);
}

TEST(IdentificationTest, BoundaryPoint) {
    // Точка точно на границе
    IdentificationGraph graph = createSimple2DGraph();
    
    Eigen::VectorXd x0(2);
    x0 << 0.0f, 0.0f;  // на границе между 1 и 2
    
    auto areas = identifyAreas(graph, x0);
    // Должны вернуть обе области
    ASSERT_EQ(areas.size(), 2);
    EXPECT_TRUE(std::find(areas.begin(), areas.end(), 1) != areas.end());
    EXPECT_TRUE(std::find(areas.begin(), areas.end(), 2) != areas.end());
}

TEST(IdentificationTest, UnboundedArea) {
    // Точка далеко за пределами всех кластеров
    IdentificationGraph graph = createSimple2DGraph();
    
    Eigen::VectorXd x0(2);
    x0 << 100.0f, 100.0f;
    
    auto areas = identifyAreas(graph, x0);
    // Должна вернуть неограниченную область (обычно 0)
    ASSERT_EQ(areas.size(), 1);
    EXPECT_EQ(areas[0], 0);
}
```

### 4.6.2. Интеграционные тесты

**Инструменты**: Python для генерации тестовых данных

**Детали реализации**:

1. **Синтетические данные**:
   - Сгенерировать известные области Θᵢ (например, полиномиальные границы)
   - Создать контрольные точки на границах
   - Построить граф через Шаги 1-3
   - Протестировать идентификацию на случайных точках
   - Проверить, что результат совпадает с ground truth

2. **Реальные данные** (если есть):
   - Взять набор данных с известной классификацией
   - Построить граф
   - Разделить на train/test
   - На test: для каждой точки x₀ проверить, что идентификатор возвращает правильный класс

**Обоснование**:
- Unit-тесты проверяют базовую корректность
- Интеграционные тесты проверяют весь конвейер от данных до идентификации
- Сравнение с ground truth даёт метрику точности

### 4.6.3. Статистическая валидация

**Инструменты**: Python (scikit-learn), CSV

**Детали реализации**:

```python
# Генерация тестовых данных
import numpy as np
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=10000, n_features=5, n_classes=3, ...)

# Построение графа (C++ программа)
# ./build_grafs --input train.csv --output graph.bin

# Идентификация на тестовых данных
# ./identify --graph graph.bin --input test.csv --output predictions.csv

# Оценка точности
predictions = np.loadtxt('predictions.csv')
accuracy = np.mean(predictions == y_test)
print(f"Accuracy: {accuracy:.4f}")
```

**Целевые метрики**:
- Точность (accuracy) > 95% на тестовых данных
- Полнота (recall) > 90% для каждого класса
- F1-score > 0.9

**Обоснование**:
- Статистическая валидация на реальных/синтетических данных - итоговая проверка
- Показывает, что весь конвейер работает корректно в практике
- Позволяет сравнить с baseline (например, k-NN, SVM)

---

## 4.7. Обработка ошибок и исключений

### 4.7.1. Типичные ошибки

1. **Узел не найден**:
   - Причина: некорректный NodeId, устаревший граф
   - Решение: проверить, что граф загружен полностью, NodeId корректен

2. **Функция не определена в точке**:
   - Причина: x' вне домена Ω (из-за аппроксимации или ошибки)
   - Решение: расширить домен с запасом, или вернуть "неопределённо"

3. **Пустой список current_nodes**:
   - Причина: x₀ не попадает ни в одну область (возможно, выброс)
   - Решение: вернуть неограниченную область i₀ или специальный код ошибки

4. **Нарушение топологии** (несколько пересечений):
   - Причина: ошибка в Шагах 1-3, некорректный граф
   - Решение: strict_mode = false вернуть все пересекающиеся области, иначе исключение

### 4.7.2. Исключения

**Инструменты**: C++ исключения, коды ошибок

**Детали реализации**:

```cpp
class IdentificationError : public std::runtime_error {
public:
    enum ErrorCode {
        NODE_NOT_FOUND,
        FUNCTION_UNDEFINED,
        NO_AREA_FOUND,
        TOPOLOGY_VIOLATION,
        INVALID_GRAPH
    };
    
    IdentificationError(ErrorCode code, const std::string& msg)
        : std::runtime_error(msg), code(code) {}
    
    ErrorCode code;
};

std::vector<int> identifyAreasSafe(
    const IdentificationGraph& graph,
    const Eigen::VectorXd& x0,
    const IdentificationConfig& config) {
    
    try {
        return identifyAreas(graph, x0, config);
    } catch (const std::out_of_range& e) {
        // Узел не найден в unordered_map
        throw IdentificationError(IdentificationError::NODE_NOT_FOUND, e.what());
    } catch (const EvaluationError& e) {
        // Функция не определена
        throw IdentificationError(IdentificationError::FUNCTION_UNDEFINED, e.what());
    } catch (const TopologyError& e) {
        // Нарушение топологии
        if (config.strict_mode) {
            throw IdentificationError(IdentificationError::TOPOLOGY_VIOLATION, e.what());
        } else {
            // Tolerant mode: вернуть пустой список или все возможные
            return {};
        }
    }
}
```

**Обоснование**:
- Чёткие коды ошибок помогают вызывающему коду обрабатывать исключения
- Два режима: strict (падать при ошибках) и tolerant (возвращать пусто/частичный результат)
- В промышленных приложениях tolerant mode предпочтительнее

---

## 4.8. Производительность и оптимизация

### 4.8.1. Сложность алгоритма

Из Paper 2, раздел 4:
```
N_op < Σ_{i=1}^{n} N_i (c_i + d + 2f) ≤ h Σ_{i=1}^{n} N_i
```
где:
- N_i - количество элементов (троек) уровня i
- c_i - операции вычисления A (зависит от типа функции)
- d - вычитание координат
- f - операции сравнения

**Оценка для типичного случая**:
- n = 5 (размерность)
- N_i: N₁ = 50, N₂ = 100, N₃ = 150, N₄ = 100, N₅ = 50 (сумма 450)
- c_i: полином степени 3 → O(n_domain²) ≈ 10-20 операций
- Итого: N_op ≈ 450 × (20 + 1 + 2) ≈ 10⁢350 операций на точку

**Время**:
- На CPU: 10³-10⁴ операций → ~1 мкс на точку
- Для 10⁶ точек: ~1-10 секунд
- Приемлемо для большинства приложений

### 4.8.2. Профилирование

**Инструменты**: perf, gprof, Valgrind Callgrind

**Детали реализации**:
```bash
# Linux
perf record -g ./identify --graph graph.bin --input points.csv
perf report

# Или с gprof
g++ -pg ... 
./identify
gprof identify gmon.out > analysis.txt
```

**Что смотреть**:
- hottest функции: `evaluateFunction`, `filterByInequality`, `projectX0`
- Если `evaluateFunction` доминирует → оптимизировать вычисление A (кэш, предвычисление)
- Если `filterByInequality` → уменьшить количество узлов на ранних шагах (лучшая кластеризация)

### 4.8.3. Оптимизации

1. **Предвычисление проекций x₀**:
   - x_proj для каждого уровня вычисляется один раз, а не для каждого узла
   - Уже реализовано в `filterByInequality`

2. **Кэширование A(x')**:
   - Одни и те же x_proj могут встречаться для разных узлов одного уровня
   - Кэш по (node_id, хэш(x_proj))

3. **Ранняя остановка**:
   - Если на каком-то шаге current_nodes пуст → сразу вернуть неограниченную область
   - Не обрабатывать последующие уровни

4. **Индексация**:
   - Использовать `level1_index`, `level2_index` для быстрого поиска детей
   - Вместо обхода `children` и группировки

5. **Векторизация**:
   - Вычисления A(x') можно векторизовать (SSE/AVX) для нескольких x_proj одновременно
   - Но обычно m_small (число узлов уровня) < 100, векторизация не даёт большого выигрыша

---

## 4.9. Расширенные возможности

### 4.9.1. Вероятностная идентификация

**Инструменты**: распределения, Монте-Карло

**Детали реализации**:

Вместо детерминированного вывода области, вернуть вероятности:

```cpp
std::unordered_map<int, float> identifyProbabilistic(
    const IdentificationGraph& graph,
    const Eigen::VectorXd& x0,
    int n_samples = 1000) {
    
    std::unordered_map<int, int> counts;
    
    for (int sample = 0; sample < n_samples; ++sample) {
        // Сэмплировать границу с учётом Δᵢⱼ (случайное смещение)
        IdentificationGraph perturbed_graph = perturbGraph(graph, sample);
        
        // Запустить обычную идентификацию
        auto areas = identifyAreas(perturbed_graph, x0);
        
        for (int area : areas) {
            counts[area]++;
        }
    }
    
    // Нормализовать
    std::unordered_map<int, float> probabilities;
    for (const auto& [area, count] : counts) {
        probabilities[area] = static_cast<float>(count) / n_samples;
    }
    
    return probabilities;
}
```

**Обоснование**:
- Позволяет оценить уверенность идентификации
- Полезно для принятия решений в условиях неопределённости
- Медленнее в n_samples раз (n_samples=100-1000)

### 4.9.2. Поиск ближайшей границы

**Инструменты**: оптимизация, градиентный спуск

**Детали реализации**:

После идентификации области Θᵢ, найти ближайшую точку на границе:

```cpp
Eigen::VectorXd findNearestBoundary(
    const IdentificationGraph& graph,
    const Eigen::VectorXd& x0,
    int area_i,
    const BoundarySearchConfig& config) {
    
    // Найти все границы области i (все узлы, где i встречается как верхняя)
    std::vector<NodeId> boundaries = getBoundariesOfArea(graph, area_i);
    
    // Для каждой границы: минимизировать расстояние от x0 до (x', A(x'))
    // Это задача минимизации: min ||x0 - (x', A(x'))||²
    // Или проще: найти минимум по x' ∈ Ω функции f(x') = ||x0' - x'||² + (x0ₗ - A(x'))²
    
    float min_dist = std::numeric_limits<float>::max();
    Eigen::VectorXd best_point;
    
    for (const auto& node_id : boundaries) {
        const auto& func = graph.functions.at(node_id);
        const auto& domain = getDomain(graph, node_id);
        
        // Запустить оптимизатор (L-BFGS-B) для минимизации f(x')
        auto result = optimizeBoundaryDistance(x0, func, domain, config);
        
        if (result.distance < min_dist) {
            min_dist = result.distance;
            best_point = result.point;  // (x', A(x'))
        }
    }
    
    return best_point;
}
```

**Обоснование**:
- Полезно для диагностики: "как нужно изменить параметры, чтобы перейти в другую область?"
- Применение в управлении: найти границу и двигаться в её сторону
- Требует дополнительной оптимизации, но выполняется редко (по запросу)

### 4.9.3. Многокритериальная идентификация

**Инструменты**: Pareto-фронт, взвешивание

**Детали реализации**:

Если у области несколько "подобластей" (разные i с одинаковыми параметрами):
- Использовать дополнительные критерии: стоимость, энергопотребление, риск
- Взвешенная сумма: score = w₁·dist + w₂·cost + ...
- Выбрать область с минимальным score

**Обоснование**:
- В реальных задачах одна и та же область Θᵢ может соответствовать разным состояниям
- Нужно учитывать дополнительные факторы помимо параметров
- Легко расширяется через модификацию `analyzeFinalSequence`

---

## 4.10. Документация и тестирование

### 4.10.1. Unit-тесты (продолжение)

**Тесты на производительность**:
```cpp
TEST(IdentificationPerformance, LargeBatch) {
    IdentificationGraph graph = loadGraph("large_graph.bin");
    
    std::vector<Eigen::VectorXd> batch(10000, Eigen::VectorXd::Random(5));
    
    auto start = std::chrono::high_resolution_clock::now();
    auto results = identifyBatch(graph, batch);
    auto end = std::chrono::high_resolution_clock::now();
    
    double time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    EXPECT_LT(time_ms / batch.size(), 1.0);  // <1 мс на точку
}
```

### 4.10.2. Интеграционные тесты с реальными данными

**Сценарий**:
1. Подготовить датасет (например, Iris: 3 класса, 4 признака)
2. Построить граф на training set (Шаги 1-3)
3. Запустить идентификацию на test set
4. Сравнить предсказанные классы с истинными
5. Отчёт: accuracy, confusion matrix

**Автоматизация**:
```bash
#!/bin/bash
# test_identification_pipeline.sh

# 1. Построение графа
./build_graph --train train.csv --output graph.bin

# 2. Идентификация
./identify --graph graph.bin --input test.csv --output predictions.csv

# 3. Оценка
python evaluate.py --true test_labels.csv --pred predictions.csv

# 4. Проверка метрик
ACC=$(python get_accuracy.py)
if (( $(echo "$ACC < 0.95" | bc -l) )); then
    echo "FAIL: accuracy = $ACC < 0.95"
    exit 1
fi
echo "PASS: accuracy = $ACC"
```

### 4.10.3. Документация

**Doxygen**:
```cpp
/**
 * @brief Идентифицирует область(и) для точки x₀
 * @param graph Граф границ (результат Шага 3)
 * @param x0 Точка в Eₙ для идентификации
 * @param config Конфигурация (режим, погрешности)
 * @return Вектор номеров областей (может быть несколько для граничных точек)
 * @throws IdentificationError При ошибках (strict_mode)
 *
 * Алгоритм соответствует Paper 2, Алгоритм 1.
 * Гарантирует корректность при условии, что graph корректен
 * (все топологические свойства выполнены).
 *
 * Пример:
 * @code
 *   auto areas = identifyAreas(graph, x0);
 *   if (areas.size() == 1) {
 *       std::cout << "Точка в области " << areas[0] << "\n";
 *   } else {
 *       std::cout << "Точка на границе областей: ";
 *       for (int a : areas) std::cout << a << " ";
 *       std::cout << "\n";
 *   }
 * @endcode
 *
 * @see step3_postprocessing, IdentificationConfig
 */
std::vector<int> identifyAreas(
    const IdentificationGraph& graph,
    const Eigen::VectorXd& x0,
    const IdentificationConfig& config = IdentificationConfig());
```

**Руководство пользователя**:
- Быстрый старт: 5 шагов от графа до идентификации
- Примеры: 2D визуализация, 3D срезы
- Настройка параметров: strict_mode, tolerances
- Устранение неполадок: частые ошибки и их причины

---

## 4.11. Критерии приёмки Шага 4

### 4.11.1. Функциональные

- [ ] Алгоритм возвращает корректные области для всех тестовых точек (accuracy > 95%)
- [ ] Граничные точки (x₀ ∈ Υᵢⱼ) возвращают обе области i и j
- [ ] Точки вне всех кластеров возвращают неограниченную область i₀
- [ ] Соответствие Теореме 3 (x₀ ∈ Θᵢ ⇔ алгоритм возвращает i)
- [ ] Обработка ошибок: исключения в strict_mode, graceful degradation в tolerant

### 4.11.2. Производительность

- [ ] Время идентификации одной точки: < 1 мс (CPU, n=5, N=500)
- [ ] Пакетная обработка 10⁴ точек: < 10 секунд
- [ ] Память: < 100 МБ на граф + кэш
- [ ] Ускорение параллельной версии: >4× на 8 ядрах

### 4.11.3. Качество кода

- [ ] Покрытие unit-тестами: >80%
- [ ] Нет утечек памяти (Valgrind)
- [ ] Обработка всех ожидаемых исключений
- [ ] Логирование ключевых шагов (опционально)

### 4.11.4. Документация

- [ ] Doxygen для всех публичных API
- [ ] Примеры: simple_2d, batch_processing, error_handling
- [ ] Руководство пользователя с инструкциями
- [ ] Технический отчёт с результатами валидации

---

## 4.12. Интеграция в полный конвейер

### 4.12.1. Командная строка

**Инструменты**: CLI11, Boost.Program_options

**Детали реализации**:

```bash
# Построение полного конвейера
./mixed_approximation \
    --step1 --step2 --step3 --step4 \
    --input data/points.csv \
    --output results/final_graph.bin \
    --config config.yaml

# Только идентификация
./identify \
    --graph results/final_graph.bin \
    --query "1.5,2.3,0.8" \
    --output result.txt \
    --mode strict
```

### 4.12.2. Библиотека

**Инструменты**: статическая/динамическая библиотека

```cpp
// mixed_approximation.hpp
namespace ma {

class MixedApproximationPipeline {
public:
    MixedApproximationPipeline(const PipelineConfig& config);
    
    // Шаг 1-3: построение графа
    void buildGraph(const PointCloud& points, const PointCloud& normals);
    
    // Шаг 4: идентификация
    std::vector<int> identify(const Eigen::VectorXd& x0) const;
    
    // Сохранение/загрузка
    void save(const std::string& path) const;
    void load(const std::string& path);
    
private:
    std::unique_ptr<InitializationResult> step1_result;
    std::unique_ptr<FinalBoundaryGraph> final_graph;
    PipelineConfig config;
};

}  // namespace ma
```

**Использование**:
```cpp
ma::MixedApproximationPipeline pipeline(config);
pipeline.buildGraph(points, normals);
pipeline.save("graph.bin");

auto areas = pipeline.identify(x0);
```

**Обоснование**:
- Библиотека удобна для интеграции в другие проекты
- CLI инструменты для командной строки и скриптов
- Оба варианта должны быть предоставлены

---

## Заключение

Детализированный план Шага 4 обеспечивает:

1. **Корректность**: полное соответствие Алгоритму 1 из Paper 2, доказательство Теоремы 3
2. **Производительность**: O(∑Nᵢ) на точку, параллельная пакетная обработка
3. **Надёжность**: обработка граничных точек, погрешностей, ошибок
4. **Гибкость**: строгий/терпимый режимы, вероятностная идентификация
5. **Интеграцию**: готовый API, CLI, библиотека для использования в приложениях

**Ключевые отличия от предыдущих шагов**:
- Шаги 1-3: построение графа (разовое, дорогое)
- Шаг 4: использование графа (многократное, дешёвое)
- Шаг 4 должен быть максимально быстрым, так как выполняется для каждой диагностируемой точки

**Риски и их минимизация**:
- **Некорректный граф**: валидация перед использованием, проверка теорем 1-2
- **Медленная идентификация**: кэширование, параллелизм, оптимизация вычисления A
- **Неоднозначные результаты**: чёткие правила для граничных точек, вероятностный режим
- **Погрешности**: учёт Δᵢⱼ через Монте-Карло или аналитические поправки

План готов к реализации в режиме Code.