# План реализации метода смешанной аппроксимации границ областей

## 1. Введение и контекст

### 1.1. Исходные требования из статей

На основе анализа трёх статей С.В. Зыкина и соавторов определены ключевые требования к методу смешанной аппроксимации границ:

1. **Математическая модель данных** (Paper 1, Paper 3):
   - Области Θᵢ в n-мерном пространстве Eₙ
   - Границы Υᵢⱼ размерности n-1, n-2, ..., 0
   - Погрешность представления границ: Υᵢⱼ ⊂ Δᵢⱼ
   - Иерархическая структура через последовательные проекции Wₗ₁, Wₗ₂, ...
   - Границы разбиваются на области однозначности Υᵢq₁ⱼ₁

2. **Алгоритм идентификации** (Paper 2):
   - Использует функции Aᵢq₁ⱼ₁(x') для определения принадлежности области
   - Работает с иерархической структурой границ
   - Требует вычисления значений аппроксимирующих функций в точках

3. **Ключевое требование** (все статьи):
   - Метод должен быть адаптирован для представления границ, а не для аппроксимации точек поверхностей
   - Критерий оптимизации должен учитывать погрешность Δᵢⱼ
   - Границы должны удовлетворять топологическим требованиям (Свойство 4, 5, 6)

### 1.2. Отличия от классических методов аппроксимации

Классические методы аппроксимации (многочлены Тейлора, сплайны, МНК) минимизируют отклонение от заданных точек. Для границ областей требуется:

- **Аппроксимация с отступом**: граница должна проходить на расстоянии от точек, а не через них
- **Учёт погрешности**: Δᵢⱼ задаёт допустимую область отклонения
- **Гарантия топологии**: отсутствие ложных экстремумов и точек перегиба
- **Стыковка поверхностей**: непрерывность касательных в местах соединения

---

## 2. Математический формализм метода смешанной аппроксимации

### 2.1. Постановка задачи

Для каждой границы Υᵢq₁ⱼ₁ размерности n-1 задано:
- Множество контрольных точек P = {p₁, p₂, ..., pₘ} ⊂ Eₙ
- Для каждой точки pₖ известна нормаль nₖ (направление "внутрь" области Θᵢ)
- Погрешность Δᵢⱼ: ∀p ∈ Υᵢⱼ, B(p, rᵢⱼ) ⊂ Δᵢⱼ, где rᵢⱼ = min||Υᵢⱼ - ∂Δᵢⱼ||

**Требуется**: построить однозначную непрерывную функцию Aᵢq₁ⱼ₁: Ωᵢq₁ⱼ₁ → ℝ, где Ωᵢq₁ⱼ₁ = Wₗ₁Υᵢq₁ⱼ₁ ⊂ Eₙ₋₁, такую что:

1. Граница: Γᵢq₁ⱼ₁ = {x ∈ Eₙ | xₗ₁ = Aᵢq₁ⱼ₁(x'), x' ∈ Ωᵢq₁ⱼ₁}
2. Отклонение: ∀p ∈ P, dist(p, Γᵢq₁ⱼ₁) ≥ dₘᵢₙ (задаётся экспертом или вычисляется)
3. Погрешность: Γᵢq₁ⱼ₁ ⊂ Δᵢⱼ
4. Качество: минимизировать функционал J = J₁ + λJ₂ + μJ₃

### 2.2. Функционал качества (адаптированный критерий)

**J₁ - отклонение от заданного направлению**:
```
J₁ = Σₖ [nₖ · (∇Aᵢq₁ⱼ₁(x'ₖ) - n̂ₖ)]²
```
где:
- x'ₖ = Wₗ₁pₖ - проекция контрольной точки
- n̂ₖ - желаемое направление нормали (нормализованное)
- ∇A - градиент функции A

**Примечание о нормалях**: В исходных данных (результатах кластерного/дискриминантного анализа) нормали к границам обычно не заданы. Возможные подходы:
1. **Экспертное задание**: нормали определяются исходя из семантики задачи (например, направление "внутрь" области)
2. **Вычисление через градиент**: после построения начальной аппроксимации A₀ вычислить nₖ = (∇A₀(x'ₖ), -1) / ||(∇A₀, -1)||
3. **Эвристика из кластеризации**: использовать вектор от центроида кластера к точке pₖ (но это приближение)
4. **Альтернативный функционал**: если нормали недоступны, заменить J₁ на минимизацию расстояния до границы: J₁ = Σₖ dist(pₖ, Γᵢq₁ⱼ₁)²

В данной реализации предполагается, что нормали nₖ задаются априори (экспертно) или вычисляются на основе начального приближения.

**J₂ - сглаживание (гарантия отсутствия ложных экстремумов)**:
```
J₂ = ∫_{Ωᵢq₁ⱼ₁} ||Hess(A)||² dx'
```
где Hess(A) - матрица Гессе функции A. Минимизация этого члена подавляет точки перегиба.

**J₃ - отклонение от границ погрешности**:
```
J₃ = ∫_{Ωᵢq₁ⱼ₁} max(0, dₘᵢₙ - dist(A(x'), Υᵢⱼ))² dx'
```
Обеспечивает, чтобы граница не выходила за пределы Δᵢⱼ.

**Коэффициенты λ, μ** - настраиваемые веса, определяющие компромисс между точностью, гладкостью и соблюдением погрешности.

### 2.3. Смешанный подход

**Смешанная аппроксимация** предполагает использование:
- **Глобальных базисных функций** (многочлены, тригонометрические) для общего поведения
- **Локальных поправок** (сплайны, радиальные базисные функции) для уточнения в областях с высокой вариацией

Форма:
```
A(x') = A₀(x') + Σᵢ cᵢ φᵢ(x')
```
где:
- A₀(x') - глобальная аппроксимация (например, полином степени p)
- φᵢ(x') - локальные базисные функции (например, RBF или B-сплайны)
- cᵢ - коэффициенты локальных поправок

---

## 3. Структура данных

### 3.1. Единые структуры данных

Все шаги используют **единый тип** `BoundaryGraph`, определённый в документе [`interface_specification.md`](plans/interface_specification.md). Краткое описание:

**BoundaryGraph** - главная структура, передаваемая между шагами:
- `n_dimensions` и `projection_axes`
- `nodes: unordered_map<NodeId, NodeData>`
- `level_nodes: vector<vector<NodeId>>` для индексации по уровням
- `config: PipelineConfig`

**NodeId** - уникальный идентификатор границы:
- `i, j: int` - индексы областей
- `q: vector<int>` - индексы проекций (длина зависит от уровня)
- Хэширование для использования в unordered_map

**NodeData** - данные узла:
- `id, level, parent_id, children_ids`
- `domain: Domain` (min, max)
- `orientation: Orientation` (UPPER/LOWER)
- `point_indices: vector<int>` - исходные точки
- `approx_result: unique_ptr<ApproximationResult>` (заполняется на Шаге 2)

**ApproximationResult** - результат аппроксимации:
- `type: ApproximationType`
- `quality_metric: float`
- `verification: VerificationReport`
- `function: unique_ptr<ApproximationFunction>`

**Orientation** (вместо p=0/1):
- `UPPER = 0` (верхняя граница: A(x') ≥ xₗ)
- `LOWER = 1` (нижняя граница: A(x') ≤ xₗ)

### 3.2. Иерархическая структура

Граф строится рекурсивно:
- **Корни** (уровень 1): границы размерности n-1 между областями Θᵢ и Θⱼ
- **Дети**: границы проекций (уровень 2: n-2, ..., уровень n: 0)
- **Связи**: parent_id, children_ids обеспечивают обход

Индексация `level_nodes[level]` позволяет быстро получить все узлы определённого уровня.

### 3.3. Хранение в базе данных

Таблицы:
- `boundaries` - метаданные границ (id, оси проекции, ссылки на родителя/детей)
- `approximation_functions` - параметры аппроксимирующих функций (тип, коэффициенты)
- `control_points` - контрольные точки с нормалями
- `tolerance_zones` - зоны погрешности Δᵢⱼ
- `domain_bounds` - границы областей однозначности Ωᵢq₁ⱼ₁

---

## 4. Алгоритм построения аппроксимации границ

### 4.1. Общая схема

```
Алгоритм BuildBoundaryApproximation(Υᵢⱼ, P, nₖ, Δᵢⱼ):
    
1. ИНИЦИАЛИЗАЦИЯ:
   - Определить оси проекций l₁, l₂, ..., lₙ (выбор по минимизации условной вариации)
   - Построить иерархию областей однозначности Υᵢq₁ⱼ₁, Υᵢq₁q₂ⱼ, ...
   - Для каждой Υᵢq₁...qₛⱼ распределить контрольные точки P по областям однозначности
   
2. ДЛЯ КАЖДОЙ области однозначности Υᵢq₁...qₛⱼ (в порядке снижения размерности):
   
   2.1. Подготовка данных:
       - Получить проекции контрольных точек: x' = Wₗₛ...Wₗ₁p
       - Построить выпуклую оболочку Ωᵢq₁...qₛⱼ
       - Определить начальное приближение A₀(x') (полином или сплайн)
       
   2.2. Выбор типа смешанной аппроксимации:
       - Если область выпуклая и гладкая → полином + RBF
       - Если сложная форма → B-сплайны с локальными поправками
       - Если разрывная → кусочно-непрерывные сплайны
       
   2.3. Решение оптимизационной задачи:
       Минимизировать J = J₁ + λJ₂ + μJ₃
       
       Метод: L-BFGS-B с ограничениями
       - Ограничения: A(x') ∈ [min_bound, max_bound] на границе Ω
       - Параметры: λ, μ подбираются эмпирически или через кросс-валидацию
       
   2.4. Верификация:
       - Проверить топологические свойства (Свойства 3-6)
       - Оценить отклонение от Δᵢⱼ
       - Проверить отсутствие ложных экстремумов
       
   2.5. Если не прошла верификация:
       - Увеличить сложность базиса (степень полинома, количество RBF)
       - Добавить контрольные точки в проблемных областях
       - Перейти к 2.3
       
3. ПОСТ-ОБРАБОТКА:
   - Удалить границы, удовлетворяющие условию (x,y)=0 (параллельность)
   - Построить граф иерархии
   - Сохранить результаты в структуру данных
   
4. ВОЗВРАТ: иерархическая структура границ
```

### 4.2. Критерии остановки

1. **По качеству аппроксимации**:
   - J < ε₁ (достигнута требуемая точность)
   - Отклонение от контрольных точек в пределах допуска

2. **По сложности модели**:
   - Достигнута максимальная степень полинома
   - Достигнуто максимальное количество локальных поправок
   - Условие переобучения: качество на новых точках ухудшается

3. **По топологии**:
   - Все Свойства 3-6 выполнены
   - Граница компактна и локально компактна

### 4.3. Выбор осей проекций

**Критерий**: минимизировать условную вариацию границы при проекции.

Алгоритм:
```
Для каждой координаты l = 1..n:
    - Вычислить условную вариацию Var(A | xₗ = const)
    - Оценить сложность границы в проекции (количество областей однозначности)
    
Выбрать l₁ с минимальной условной вариацией
Для каждой Υᵢq₁ⱼ₁ выбрать l₂ аналогично в подпространстве
...
```

---

## 5. Адаптация критерия оптимизации

### 5.1. Учёт погрешности Δᵢⱼ

Погрешность Δᵢⱼ задаётся как n-мерная компактная область. На практике:

1. **Глобальная погрешность**: Δᵢⱼ = {x | ||x - Υᵢⱼ|| ≤ rᵢⱼ}
2. **Локальная погрешность**: rᵢⱼ может зависеть от точки (например, больше в областях с разреженными данными)

В функционале J₃:
```
dist(A(x'), Υᵢⱼ) = min_{y ∈ Υᵢⱼ} ||(x', A(x')) - y||
```
На практике:
- Использовать приближение: dist ≈ |A(x') - A₀(x')|, где A₀ - начальное приближение
- Или строить остовное представление Δᵢⱼ и вычислять расстояние до него

### 5.2. Обеспечение топологических свойств

**Свойство 3** (однозначность пересечений):
- После построения Aᵢq₁ⱼ₁ проверить: для любого x₀, S ∩ S(i₁) ∩ S(i₂) содержит ≤ 1 точки
- Практическая проверка: дискретизировать Ω и проверить уникальность решений

**Свойство 4 и 5** (иерархическая согласованность):
- Границы проекций должны быть согласованы с родительской границей
- Проверка: Aᵢq₁ⱼ₁(x') должна быть непрерывной на границах областей Ωᵢq₁ⱼ₁

**Лемма 1** (корректность для алгоритма идентификации):
- Убедиться, что Wₛ₋₁x₀ ∈ Θᵢq₁...qₛ для всех s
- Это обеспечивается корректным построением иерархии

### 5.3. Настройка параметров λ и μ

**Метод 1**: экспертная настройка
- λ (вес гладкости): 0.1 - 1.0 (больше гладкости для "гладких" границ)
- μ (вес погрешности): 1.0 - 10.0 (жёсткое соблюдение погрешности)

**Метод 2**: автоматическая через L-кривую
- Построить парето-фронт (J₁ vs J₂+J₃)
- Выбрать точку с оптимальным компромиссом

**Метод 3**: адаптивный
- Начинать с малых λ, μ
- Увеличивать, если не выполняются топологические свойства

---

## 6. Алгоритм верификации качества

### 6.1. Проверка топологических свойств

```python
def verify_topological_properties(boundary_graph):
    # Свойство 3: однозначность пересечений
    for x0 in sample_points():
        S = {x | W_l1 x == W_l1 x0}
        intersections = []
        for boundary in graph.boundaries:
            if S ∩ boundary Υᵢq₁ⱼ₁:
                intersections.append(boundary.id)
        # Проверить, что для любых двух разных id пересечение ≤ 1 точки
        assert check_uniqueness(intersections)
    
    # Свойство 4, 5: иерархическая согласованность
    for boundary in graph.boundaries:
        if boundary.level < n-1:
            # Проверить, что проекции согласованы
            assert check_projection_consistency(boundary)
    
    # Проверка непрерывности на границах областей однозначности
    for boundary in graph.boundaries:
        assert check_continuity_on_domain_boundary(boundary)
    
    return True
```

### 6.2. Проверка геометрических свойств

1. **Отсутствие ложных экстремумов**:
   - Найти все критические точки Hess(A) = 0
   - Проверить, что они соответствуют ожидаемым (если должны быть)

2. **Компактность**:
   - Проверить, что Ωᵢq₁ⱼ₁ ограничена
   - Проверить, что Γᵢq₁ⱼ₁ замкнута

3. **Стыковка поверхностей**:
   - На границах Ωᵢq₁ⱼ₁ проверить равенство значений A из смежных областей
   - Проверить непрерывность производных

### 6.3. Проверка погрешности

```
Для каждой границы Υᵢq₁ⱼ₁:
    Для всех x ∈ Γᵢq₁ⱼ₁:
        dist(x, Δᵢⱼ) ≤ 0  (граница должна быть внутри Δᵢⱼ)
```

Практически:
- Выбрать набор тестовых точек на Γᵢq₁ⱼ₁
- Проверить, что они удовлетворяют ограничениям Δᵢⱼ

---

### 6.4. Проверка k-размытости (Paper 1, Определение 1, Теоремы 3-4)

**Теоретическое обоснование**:

k-размытость - ключевое свойство, обеспечивающее корректность алгоритма идентификации (Paper 2). Определение:

> Область Θᵢ называется k-размытой, если для любой точки x ∈ ∂Θᵢ существует шар B(x, k), такой что:
> - B(x, k) ⊂ Θᵢ (полностью содержится в одной области)
> - Или B(x, k) ∩ ∂Θᵢ = ∅ (не пересекает границу, кроме, возможно, x)
> 
> Или более строго: для любой точки x ∈ ∂Θᵢ и любого y ∈ B(x, k) выполняется: y ∈ Θᵢ или y ∈ Θⱼ, где Θⱼ - соседняя область через границу Υᵢⱼ.

**Интерпретация для границ**:
- Граница Υᵢⱼ должна быть "достаточно гладкой" и не иметь мелких "выступов" или "впадин" размера меньше k
- Это гарантирует, что при идентификации по x₀ с некоторым отклонением результат будет стабильным

**Практическая проверка**:

Для каждой границы Υᵢq₁ⱼ₁:

1. **Выбор тестовых точек**:
   - Взять контрольные точки pₖ, принадлежащие этой границе
   - Дополнительно: дискретизировать границу Γᵢq₁ⱼ₁ (вычислить A(x') на сетке Ω)

2. **Для каждой точки p на границе**:
   - Вычислить направление нормали nₖ (внутрь области Θᵢ)
   - Рассмотреть шар B(p, k) (в Eₙ)
   - Проверить, что B(p, k) не пересекает другие границы Υₖₗ, где (k,l) ≠ (i,j)
     - Или что пересечение только с Υᵢⱼ (т.е. шар лежит в Θᵢ ∪ Θⱼ)

3. **Критерий**:
   - Если для всех точек p условие выполнено → граница k-размытая
   - Если найдена точка, где шар пересекает третью область Θₘ (m≠i, j) → нарушение k-размытости

**Упрощённый алгоритм** (без явного построения шара):

```cpp
bool checkKBlurred(
    const BoundaryGraph& graph,
    const NodeId& boundary_id,
    float k
) {
    const auto& node = graph.nodes.at(boundary_id);
    const auto& points = node.point_indices;
    
    for (int point_idx : points) {
        Eigen::VectorXd p = graph.all_points[point_idx];
        Eigen::VectorXd n = graph.all_normals[point_idx];  // нормаль "внутрь" Θᵢ
        
        // Шар B(p, k): рассмотреть точки на расстоянии k в разных направлениях
        // Упрощение: проверить только точку p + k·n (вглубь Θᵢ) и p - k·n (вглубь Θⱼ)
        
        Eigen::VectorXd p_inside_i = p + k * n;
        Eigen::VectorXd p_inside_j = p - k * n;
        
        // Определить, к какой области принадлежат эти точки с помощью упрощённой идентификации
        int area_i = quickIdentify(graph, p_inside_i);
        int area_j = quickIdentify(graph, p_inside_j);
        
        // Ожидаем, что area_i == i и area_j == j (или наоборот)
        // Если area_i == i и area_j == j → OK
        // Если area_i или area_j равен другой области → нарушение
        
        if (area_i != node.id.i && area_i != node.id.j) {
            return false;  // шар заходит в третью область
        }
        if (area_j != node.id.i && area_j != node.id.j) {
            return false;
        }
    }
    
    return true;
}
```

**Примечание**: Функция `quickIdentify` - упрощённая версия алгоритма идентификации, которая работает быстрее, но может быть менее точной. Для полной проверки можно использовать полный алгоритм, но это дорого.

**Альтернативный подход** (более точный, но вычислительно intensive):

1. Построить аппроксимацию всех границ (уже есть)
2. Для каждой точки p на границе Υᵢⱼ:
   - Вычислить значение всех функций A в точке p (все границы, проходящие через p)
   - Убедиться, что только две границы имеют значение, близкое к xₗ (координате вдоль l₁)
   - Или: проверить, что в шаре B(p, k) нет точек, где выполняется неравенство для третьей области

**Интеграция в верификацию**:

Проверка k-размытости должна выполняться после построения всех границ (Шаг 2) и перед пост-обработкой (Шаг 3). Если граница не является k-размытой:

1. Попробовать увеличить k (если k задаётся как параметр)
2. Увеличить сложность аппроксимации (убрать мелкие "выступы")
3. В крайнем случае: пометить границу как проблемную и использовать в идентификации с осторожностью

**Обоснование**:

- k-размытость гарантирует, что алгоритм идентификации (Paper 2) будет устойчив к малым возмущениям входных данных
- Без k-размытости возможны "скачки" в идентификации при малом изменении x₀
- Теоремы 3 и 4 в Paper 1 доказывают, что k-размытость обеспечивает корректность и устойчивость

---

## 7. Интеграция с алгоритмом идентификации

### 7.1. Требования к интерфейсу

Алгоритм идентификации (Paper 2, Алгоритм 1) требует:
- Доступ к функциям Aᵢq₁...qₛⱼₚ(x') для вычисления на шагах 1..n-1
- Возможность проверки неравенств: A(x') ≤ xₗ (для p=1, LOWER) или A(x') ≥ xₗ (для p=0, UPPER)
- Получение узлов по индексам (i, j, q1, q2, ...) и их фильтрация

**Интерфейс** должен работать с `BoundaryGraph` из [`interface_specification.md`](plans/interface_specification.md):

```cpp
class IdentificationAPI {
public:
    explicit IdentificationAPI(const BoundaryGraph& graph);
    
    // Получить все узлы уровня
    std::vector<NodeId> get_nodes_at_level(int level) const;
    
    // Получить детей узла
    std::vector<NodeId> get_children(const NodeId& node_id) const;
    
    // Вычислить A(x') для узла
    float evaluate(const NodeId& node_id, const Eigen::VectorXd& x_proj) const;
    
    // Проверить неравенство для узла
    bool check_inequality(
        const NodeId& node_id,
        const Eigen::VectorXd& x0,
        int level,
        const std::vector<int>& projection_axes
    ) const;
    
    // Проекция x0 вдоль первых (level-1) осей
    Eigen::VectorXd project_x0(
        const Eigen::VectorXd& x0,
        int level,
        const std::vector<int>& projection_axes
    ) const;
};
```

**Ключевые моменты**:
- Используется `Orientation` (UPPER/LOWER) вместо `p=0/1`
- `NodeId` содержит `i, j, q` (вектор индексов проекций)
- Доступ по `level_nodes[level]` для быстрого получения узлов уровня

### 7.2. Реализация Алгоритма 1

Алгоритм 1 из Paper 2 (с использованием единых структур):

```cpp
std::vector<int> identify_area(
    const BoundaryGraph& graph,
    const Eigen::VectorXd& x0,
    const IdentificationConfig& config
) {
    IdentificationAPI api(graph);
    int n = graph.n_dimensions;
    
    // Шаг 1: фильтрация узлов уровня 1
    auto current_nodes = api.get_nodes_at_level(1);
    current_nodes = filter_nodes(api, x0, current_nodes, 1);
    
    // Шаги 2..n-1
    for (int level = 2; level <= n-1; ++level) {
        std::vector<NodeId> next_nodes;
        
        for (const auto& node_id : current_nodes) {
            const auto& children = api.get_children(node_id);
            
            // Группировать детей по (i, j) (без q_s)
            std::unordered_map<std::pair<int, int>, std::vector<NodeId>> groups;
            for (const auto& child_id : children) {
                auto [i, j, q] = extract_indices(child_id);
                groups[{i, j}].insert(groups[{i, j}].end(), child_id);
            }
            
            // Для каждой группы проверить неравенство
            for (const auto& [ij, group] : groups) {
                float A_min = std::numeric_limits<float>::max();
                float A_max = -std::numeric_limits<float>::max();
                
                for (const auto& child_id : group) {
                    auto x_proj = api.project_x0(x0, level, graph.projection_axes);
                    float A_val = api.evaluate(child_id, x_proj);
                    
                    auto [i, j, q, orientation] = extract_with_orientation(child_id);
                    if (orientation == Orientation::LOWER) {
                        A_min = std::min(A_min, A_val);
                    } else {  // UPPER
                        A_max = std::max(A_max, A_val);
                    }
                }
                
                int axis = graph.projection_axes[level-1];
                float x_coord = x0(axis);
                
                if (A_min <= x_coord + config.tolerance &&
                    x_coord - config.tolerance <= A_max) {
                    next_nodes.insert(next_nodes.end(), group.begin(), group.end());
                }
            }
        }
        
        current_nodes = next_nodes;
        if (current_nodes.empty()) break;
    }
    
    // Шаг n: анализ последовательности a
    return analyze_final_sequence(api, x0, current_nodes, graph, config);
}
```

### 7.3. Финальный анализ

```cpp
std::vector<int> analyze_final_sequence(
    const IdentificationAPI& api,
    const Eigen::VectorXd& x0,
    const std::vector<NodeId>& nodes,
    const BoundaryGraph& graph,
    const IdentificationConfig& config
) {
    std::vector<std::tuple<float, int, int>> sequence;  // (a, i, j)
    
    int last_axis = graph.projection_axes.back();
    float x_last = x0(last_axis);
    
    auto x_proj = api.project_x0(x0, graph.n_dimensions, graph.projection_axes);
    
    for (const auto& node_id : nodes) {
        float A_val = api.evaluate(node_id, x_proj);
        float a = A_val - x_last;
        
        auto [i, j, q] = extract_indices(node_id);
        sequence.emplace_back(a, i, j);
    }
    
    std::sort(sequence.begin(), sequence.end(),
              [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
    
    // Анализ знаков a (см. Paper 2, Шаг n)
    bool has_pos = false, has_neg = false, has_zero = false;
    for (const auto& [a, i, j] : sequence) {
        if (std::abs(a) < config.tolerance) has_zero = true;
        else if (a > 0) has_pos = true;
        else has_neg = true;
    }
    
    if (has_zero) {
        // Точка на границе: вернуть все i и j, где |a| < tolerance
        std::set<int> areas;
        for (const auto& [a, i, j] : sequence) {
            if (std::abs(a) < config.tolerance) {
                areas.insert(i);
                areas.insert(j);
            }
        }
        return std::vector<int>(areas.begin(), areas.end());
    } else if (!has_pos || !has_neg) {
        // Все a одного знака → неограниченная область
        return {find_unbounded_area(sequence)};
    } else {
        // Есть и + и - → выбрать i такое, что i ∈ I_pos ∩ J_neg
        std::set<int> I_pos, J_neg;
        for (const auto& [a, i, j] : sequence) {
            if (a > 0) I_pos.insert(i);
            else J_neg.insert(j);
        }
        
        std::vector<int> intersection;
        for (int i : I_pos) {
            if (J_neg.count(i)) intersection.push_back(i);
        }
        
        if (intersection.size() == 1) {
            return intersection;
        } else {
            // Нарушение топологии
            if (config.strict_mode) {
                throw IdentificationError("Multiple intersections in final sequence");
            }
            return intersection;  // или пустой вектор
        }
    }
}
```

### 7.4. Обработка ошибок

```cpp
class IdentificationError : public std::runtime_error {
public:
    enum Code { NODE_NOT_FOUND, FUNCTION_UNDEFINED, TOPOLOGY_VIOLATION };
    IdentificationError(Code c, const std::string& msg) : std::runtime_error(msg), code(c) {}
    Code code;
};

std::vector<int> identify_area_safe(
    const BoundaryGraph& graph,
    const Eigen::VectorXd& x0,
    const IdentificationConfig& config
) {
    try {
        return identify_area(graph, x0, config);
    } catch (const std::out_of_range& e) {
        if (config.strict_mode) throw IdentificationError(NODE_NOT_FOUND, e.what());
        return {};
    } catch (const EvaluationError& e) {
        if (config.strict_mode) throw IdentificationError(FUNCTION_UNDEFINED, e.what());
        return {};
    } catch (const TopologyError& e) {
        if (config.strict_mode) throw IdentificationError(TOPOLOGY_VIOLATION, e.what());
        return {};
    }
}
```

---

## 8. План тестирования и валидации

### 8.1. Модульные тесты

**Тест 1: Аппроксимация простых поверхностей**
- Поверхность: плоскость, сфера, цилиндр
- Контрольные точки: равномерная сетка + шум
- Ожидание: A(x') точно воспроизводит поверхность (или с малой ошибкой)

**Тест 2: Соответствие математической модели**
- Проверка Свойств 1-6 для построенного графа
- Проверка Теоремы 1 (одна неограниченная область)
- Проверка Теоремы 2 (компактность)

**Тест 3: Алгоритм идентификации**
- Сгенерировать набор областей с известными границами
- Проверить, что для случайных точек x₀ алгоритм возвращает правильную область
- Особое внимание: точки на границах (должны возвращать обе области)

**Тест 4: Устойчивость к шуму**
- Добавить случайное смещение к контрольным точкам
- Проверить, что границы остаются в пределах Δᵢⱼ
- Проверить, что идентификация корректна

### 8.2. Интеграционные тесты

**Тест 5: Полный конвейер**
```
Контрольные точки → Аппроксимация границ → Построение графа → Идентификация → Оценка качества
```

**Тест 6: Производительность**
- Зависимость времени аппроксимации от:
  - Количества контрольных точек
  - Размерности пространства n
  - Сложности границ (количество областей однозначности)
- Оценка сложности: O(∑Nᵢ) как в Paper 2

### 8.3. Валидация на реальных данных

1. **Синтетические данные**:
   - Сгенерировать наборы данных с известной кластеризацией
   - Применить кластерный анализ (например, DBSCAN, SVM)
   - Построить границы на основе результатов
   - Проверить идентификацию на тестовой выборке

2. **Реальные данные** (если доступны):
   - Наборы из UCI Machine Learning Repository
   - Данные диагностики (медицинские, технические)
   - Сравнить с baseline (например, методом ближайших центроидов)

### 8.4. Критерии успешности

- **Точность идентификации**: > 95% на тестовых данных
- **Соблюдение топологии**: все Свойства 1-6 выполнены
- **Погрешность**: границы находятся в пределах Δᵢⱼ
- **Производительность**: время аппроксимации < 10 минут для 10⁴ точек, n ≤ 5
- **Масштабируемость**: линейная зависимость от количества элементов Nᵢ

---

## 9. Реализация

### 9.1. Выбор технологий

**Язык программирования**: C++17/20
- **Параллелизм GPU**: CUDA 11+ (для интенсивных операций)
- **Параллелизм CPU**: OpenMP 4.5+, TBB (для независимых задач)
- **Линейная алгебра**: Eigen 3.4+ (CPU), cuBLAS/cuSOLVER (GPU)
- **Алгоритмы на GPU**: Thrust (STL-подобный интерфейс)
- **Сборка**: CMake 3.18+
- **Тестирование**: Google Test 1.12+
- **Логирование**: spdlog (опционально) или std::cout
- **Профилирование**: Nsight Systems/Compute, perf, Valgrind

**Обоснование**:
- C++ обеспечивает производительность для больших данных (10⁵-10⁶ точек)
- CUDA для параллельных операций (кластеризация, проекции, QP)
- Eigen - зрелая библиотека с хорошей производительностью
- CMake - стандарт для C++ проектов, кроссплатформенность

### 9.2. Структура проекта

```
mixed_approximation/
├── include/
│   └── mixed_approximation/
│       ├── core/
│       │   ├── boundary_graph.hpp
│       │   ├── node_id.hpp
│       │   ├── node_data.hpp
│       │   ├── domain.hpp
│       │   └── approximation.hpp
│       ├── algorithms/
│       │   ├── builder.hpp
│       │   ├── optimizer.hpp
│       │   ├── verifier.hpp
│       │   └── projector.hpp
│       ├── integration/
│       │   └── identifier_api.hpp
│       ├── utils/
│       │   ├── logger.hpp
│       │   ├── checkpoint.hpp
│       │   ├── config.hpp
│       │   └── geometry.hpp
│       └── visualization/
│           └── plotter.hpp
├── src/
│   ├── core/
│   ├── algorithms/
│   ├── integration/
│   ├── utils/
│   └── visualization/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── validation/
├── examples/
│   ├── simple_2d.cpp
│   ├── synthetic_3d.cpp
│   └── real_data.cpp
├── cmake/
│   └── FindCUDA.cmake
├── CMakeLists.txt
├── config/
│   └── default.yaml
├── scripts/
│   └── run_tests.sh
├── docs/
│   ├── api.md
│   ├── mathematical_model.md
│   ├── implementation_guide.md
│   └── user_guide.md
├── requirements.txt  # для Python-скриптов (визуализация, тесты)
└── README.md
```

### 9.3. Основные модули

**builder.hpp** (Шаг 1):
```cpp
class BoundaryApproximationBuilder {
public:
    explicit BoundaryApproximationBuilder(const PipelineConfig& config);
    
    BoundaryGraph build(
        const PointCloud& points,
        const PointCloud& normals
    ) const;
    
    // Рекурсивное построение иерархии
    void build_hierarchy(
        BoundaryGraph& graph,
        const std::vector<int>& point_indices,
        int level
    ) const;
    
    // Кластеризация (GPU/CPU)
    std::vector<Cluster> cluster_points(
        const Eigen::MatrixXd& projected_points
    ) const;
    
    // Верификация иерархии
    bool verify_hierarchy(const BoundaryGraph& graph) const;
    
    // Сохранение checkpoint
    void save_checkpoint(
        const BoundaryGraph& graph,
        int level,
        const std::string& path
    ) const;
    
    // Восстановление из checkpoint
    std::optional<BoundaryGraph> load_checkpoint(
        int level,
        const std::string& path
    ) const;
};
```

**optimizer.hpp** (Шаг 2):
```cpp
class ApproximationOptimizer {
public:
    explicit ApproximationOptimizer(const OptimizerConfig& config);
    
    ApproximationResult optimize(
        const UniquenessRegion& region,
        const Domain& domain,
        const std::vector<ControlPoint>& control_points
    ) const;
    
    // Выбор типа аппроксимации
    ApproximationType select_type(
        int m_region,
        const Domain& domain,
        float curvature_est
    ) const;
    
    // Построение QP задачи
    QPProblem build_qp(
        const std::vector<ControlPoint>& points,
        const Domain& domain,
        ApproximationType type
    ) const;
    
    // Решение QP
    Eigen::VectorXd solve_qp(const QPProblem& problem) const;
    
    // Верификация результата
    VerificationReport verify(
        const ApproximationResult& result,
        const UniquenessRegion& region
    ) const;
};
```

**verifier.hpp**:
```cpp
class TopologyVerifier {
public:
    bool verify_all(const BoundaryGraph& graph) const;
    
    bool check_property_3(const BoundaryGraph& graph) const;
    bool check_property_4_5(const BoundaryGraph& graph) const;
    bool check_property_6(const BoundaryGraph& graph) const;
    
    bool check_continuity(
        const NodeData& parent,
        const NodeData& child
    ) const;
    
    bool check_no_oscillations(
        const ApproximationFunction& func,
        const Domain& domain
    ) const;
};
```

### 9.4. Конфигурация и управление

**config.yaml** (см. [`interface_specification.md`](plans/interface_specification.md)):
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

**PipelineConfig** (C++):
```cpp
struct PipelineConfig {
    int n_dimensions;
    int random_seed;
    std::string checkpoint_dir;
    bool resume;
    ErrorHandlingPolicy error_policy;
    LogLevel log_level;
    
    Step1Config step1;
    Step2Config step2;
    Step3Config step3;
    Step4Config step4;
};
```

### 9.5. Checkpoint'ы и восстановление

```cpp
class CheckpointManager {
public:
    void save(
        const BoundaryGraph& graph,
        int step,
        const std::string& dir
    ) const;
    
    std::optional<BoundaryGraph> load(
        int step,
        const std::string& dir
    ) const;
    
    bool exists(int step, const std::string& dir) const;
    
    // Автоматическое сохранение после каждого шага
    void auto_checkpoint(
        const BoundaryGraph& graph,
        int step,
        const std::string& dir
    ) const;
};
```

**Использование**:
```cpp
MixedApproximationPipeline pipeline(config);
BoundaryGraph graph;

if (config.resume) {
    auto checkpoint = checkpoint_mgr.load(1, config.checkpoint_dir);
    if (checkpoint) {
        graph = *checkpoint;
    } else {
        graph = pipeline.step1_initialize(points, normals);
    }
} else {
    graph = pipeline.step1_initialize(points, normals);
    checkpoint_mgr.save(graph, 1, config.checkpoint_dir);
}

// Шаг 2
graph = pipeline.step2_approximate(graph);
checkpoint_mgr.save(graph, 2, config.checkpoint_dir);

// Шаг 3
graph = pipeline.step3_postprocess(graph);
checkpoint_mgr.save(graph, 3, config.checkpoint_dir);
```

### 9.6. Логирование

```cpp
class Logger {
public:
    static Logger& instance();
    
    void set_level(LogLevel level);
    void set_output(const std::string& file);  // "stderr" или путь
    
    void log(LogLevel level, const std::string& message);
    void debug(const std::string& msg);
    void info(const std::string& msg);
    void warn(const std::string& msg);
    void error(const std::string& msg);
    
    // С таймером
    void log_elapsed(
        const std::string& stage,
        std::chrono::steady_clock::time_point start
    );
    
    // С индикатором прогресса
    void set_progress(int current, int total);
};
```

**Использование**:
```cpp
auto start = std::chrono::steady_clock::now();
logger.info("Starting step 2 approximation for node " + node_id.to_string());
// ... работа ...
logger.log_elapsed("Node " + node_id.to_string(), start);
```

### 9.7. CLI и библиотека

**Командная строка**:
```bash
# Полный пайплайн
./mixed_approximation \
    --config config.yaml \
    --input points.csv \
    --output graph.bin

# Только идентификация
./identify \
    --graph graph.bin \
    --query "1.5,2.3,0.8" \
    --output result.json
```

**Библиотека**:
```cpp
#include <mixed_approximation/pipeline.hpp>

int main() {
    PipelineConfig config = load_config("config.yaml");
    MixedApproximationPipeline pipeline(config);
    
    PointCloud points = load_points("points.csv");
    PointCloud normals = load_normals("normals.csv");
    
    BoundaryGraph graph = pipeline.build(points, normals);
    pipeline.save_graph(graph, "graph.bin");
    
    Eigen::VectorXd x0 = ...;
    auto areas = pipeline.identify(graph, x0);
    
    return 0;
}
```

### 9.8. Тестирование

**Google Test**:
```cpp
TEST(BuilderTest, Simple2D) {
    BoundaryGraph graph = create_simple_2d_graph();
    EXPECT_EQ(graph.nodes.size(), 5);
    EXPECT_EQ(graph.level_nodes[1].size(), 3);
}

TEST(OptimizerTest, PolynomialFit) {
    auto result = optimizer.optimize(region, domain, points);
    EXPECT_LT(result.quality_metric, 1e-3);
}

TEST(IdentificationTest, BoundaryPoint) {
    auto areas = identify_area(graph, boundary_point);
    EXPECT_EQ(areas.size(), 2);
}
```

**Валидация**:
- Модульные тесты: покрытие > 80%
- Интеграционные: полный конвейер на синтетических данных
- Производительность: время на 10⁴ точек < 10 минут (Шаги 1-3)
- Точность идентификации: > 95% на тестовых данных

---

**Примечание**: Детальная реализация каждого шага описана в отдельных документах:
- [`detailed_step1_initialization_cpp_cuda_design.md`](plans/detailed_step1_initialization_cpp_cuda_design.md)
- [`detailed_step2_approximation_cpp_cuda_design.md`](plans/detailed_step2_approximation_cpp_cuda_design.md)
- [`detailed_step3_postprocessing_cpp_cuda_design.md`](plans/detailed_step3_postprocessing_cpp_cuda_design.md)
- [`detailed_step4_identification_cpp_cuda_design.md`](plans/detailed_step4_identification_cpp_cuda_design.md)

Все шаги используют единые структуры данных из [`interface_specification.md`](plans/interface_specification.md).

---

## 10. Документация

### 10.1. Техническая документация

1. **mathematical_model.md**:
   - Формальное описание математической модели из статей
   - Доказательства теорем (кратко)
   - Связь с методом смешанной аппроксимации

2. **api.md**:
   - Детальное описание классов и методов
   - Примеры использования
   - Конфигурационные параметры

3. **implementation_guide.md**:
   - Руководство по реализации
   - Алгоритмические детали
   - Рекомендации по выбору параметров

### 10.2. Пользовательская документация

1. **user_guide.md**:
   - Пошаговые инструкции по использованию
   - Примеры для 2D, 3D случаев
   - Визуализация результатов

2. **troubleshooting.md**:
   - Типичные проблемы
   - Советы по отладке
   - Диагностика ошибок верификации

### 10.3. Научный отчёт

Для публикации/отчёта:
- **Introduction**: мотивация, связь с существующими работами
- **Method**: детальное описание метода смешанной аппроксимации
- **Mathematical Model**: обзор модели из статей
- **Algorithm**: псевдокод, сложность
- **Experiments**: тесты, сравнения, результаты
- **Discussion**: ограничения, будущая работа
- **Conclusion**: выводы

---

## 11. Этапы разработки (Roadmap)

### Этап 1: Прототипирование (2-3 недели)
- Реализация базовых классов (BoundaryRegion, ApproximationFunction)
- Простая аппроксимация полиномами (без смешивания)
- Визуализация 2D случаев

### Этап 2: Ядро метода (3-4 недели)
- Реализация смешанной аппроксимации (полином + RBF)
- Оптимизационный солвер
- Базовые проверки топологии

### Этап 3: Иерархия и проекции (2-3 недели)
- Построение иерархического графа
- Алгоритм выбора осей проекций
- Работа с многомерными случаями (n > 3)

### Этап 4: Верификация (2 недели)
- Полная проверка всех свойств модели
- Алгоритм верификации
- Отладка на синтетических данных

### Этап 5: Интеграция (1-2 недели)
- Разработка API для алгоритма идентификации
- Модификация Алгоритма 1
- Тесты на совместимость

### Этап 6: Тестирование и валидация (2-3 недели)
- Модульные тесты (покрытие > 80%)
- Интеграционные тесты
- Валидация на реальных/синтетических данных

### Этап 7: Оптимизация и документация (2 недели)
- Профилирование и оптимизация производительности
- Полная документация
- Примеры и туториалы

**Общее время**: 14-21 неделя (~3.5-5 месяцев)

---

## 12. Ожидаемые результаты

1. **Реализованный метод смешанной аппроксимации**:
   - Адаптирован для представления границ областей
   - Учитывает погрешность Δᵢⱼ
   - Гарантирует топологические свойства

2. **Библиотека/пакет** на Python:
   - Готов к использованию в исследовательских и прикладных задачах
   - Интегрируется с алгоритмом идентификации областей

3. **Тестовый набор**:
   - Набор синтетических данных разных типов
   - Примеры реальных данных (если доступны)
   - Визуализации для отладки

4. **Документация**:
   - Полное описание метода
   - Руководства по использованию
   - Научный отчёт для публикации

5. **Валидация**:
   - Подтверждение корректности на тестовых данных
   - Оценка производительности
   - Сравнение с baseline методами (если применимо)

---

## 13. Риски и ограничения

### 13.1. Теоретические риски

1. **Несуществование решения**:
   - Для некоторых конфигураций контрольных точек может не существовать функции A, удовлетворяющей всем требованиям
   - **Митигация**: разрешить небольшое нарушение J₃ (погрешность), добавить регуляризацию

2. **Неустойчивость оптимизации**:
   - Функционал J может иметь много локальных минимумов
   - **Митигация**: использовать глобальную оптимизацию (генетические алгоритмы) для начального приближения

3. **Вычислительная сложность**:
   - Для больших n и большого количества областей однозначности
   - **Митигация**: параллельные вычисления, приближённые методы

### 13.2. Практические риски

1. **Качество входных данных**:
   - Контрольные точки могут быть шумными или неполными
   - **Митигация**: предобработка, фильтрация, добавление синтетических точек

2. **Выбор параметров λ, μ**:
   - Субъективность, влияние на результат
   - **Митигация**: автоматический подбор через кросс-валидацию

3. **Визуализация многомерных границ**:
   - n > 3 невозможно визуализировать напрямую
   - **Митигация**: сечения, проекции, интерактивная визуализация

---

## 14. Заключение

Данный план описывает комплексный подход к реализации метода смешанной аппроксимации границ областей в рамках математической модели, предложенной в статьях С.В. Зыкина. Ключевые особенности:

1. **Адаптация под границы**: метод специально разработан для аппроксимации границ, а не поверхностей в целом, с учётом погрешности и топологии

2. **Смешанный подход**: комбинация глобальных и локальных базисных функций обеспечивает гибкость

3. **Иерархическая структура**: полная совместимость с алгоритмом идентификации через троекратную индексацию

4. **Верификация**: строгая проверка всех математических свойств модели

5. **Интеграция**: готовый API для использования в прикладных задачах диагностики и управления

Реализация метода позволит:
- Унифицировать представление результатов анализа данных
- Обеспечить корректную работу алгоритма идентификации областей
- Создать основу для систем поддержки принятия решений в различных областях (медицина, геологоразведка, техническая диагностика)

---

## Приложения

### Приложение A: Сводка требований из статей

| Требование | Источник | Реализация |
|------------|----------|------------|
| Границы размерности n-1, n-2, ..., 0 | Paper 1, Свойство 2 | Иерархический граф BoundaryGraph |
| Погрешность Υᵢⱼ ⊂ Δᵢⱼ | Paper 1, Свойство 2 | Класс ToleranceZone, J₃ в функционале |
| Области однозначности | Paper 1, Свойство 3 | Класс BoundaryRegion с Ωᵢq₁ⱼ₁ |
| Проекции Wₗ₁, Wₗ₂, ... | Paper 1, Свойство 3-6 | Функции project_along_axis |
| Топологические свойства 3-6 | Paper 1, Свойства 3-6 | Модуль verifier.py |
| Однозначные функции Aᵢq₁ⱼ₁ | Paper 1, формула (5) | ApproximationFunction с evaluate |
| Идентификация по x₀ | Paper 2, Алгоритм 1 | Класс BoundaryApproximationAPI |
| Линейная сложность | Paper 2, раздел 4 | O(∑Nᵢ) за счёт иерархии |

### Приложение B: Список символов

| Символ | Значение |
|--------|----------|
| Eₙ | n-мерное евклидово пространство |
| Θᵢ | Область (кластер) номер i |
| Υᵢⱼ | Граница между областями Θᵢ и Θⱼ |
| Δᵢⱼ | Область погрешности границы Υᵢⱼ |
| Wₗ | Оператор проекции вдоль оси xₗ |
| Ωᵢq₁ⱼ₁ | Область однозначности границы (домен функции A) |
| Aᵢq₁ⱼ₁ | Функция, задающая границу: xₗ₁ = A(x') |
| Γᵢq₁ⱼ₁ | Фактическая геометрическая граница |
| P | Множество контрольных точек |
| nₖ | Нормаль в контрольной точке pₖ |

### Приложение C: Пример использования

```python
# 1. Загрузка контрольных точек из результатов кластерного анализа
control_points = load_from_clustering_result('data.csv')

# 2. Определение погрешностей (например, из эксперимента)
tolerance_zones = define_tolerance_zones(control_points, method='bootstrap')

# 3. Построение аппроксимации
builder = BoundaryApproximationBuilder(config)
graph = builder.build(control_points, tolerance_zones)

# 4. Верификация
verifier = TopologyVerifier()
assert verifier.verify_all(graph)

# 5. Создание API для идентификации
api = BoundaryApproximationAPI(graph)

# 6. Идентификация области для нового объекта
x0 = np.array([1.5, 2.3, 0.8])
area_id = identify_area(x0, api)
print(f"Объект принадлежит области {area_id}")

# 7. Визуализация (для 2D/3D)
plotter = BoundaryPlotter(graph)
plotter.show_2d_projection(axes=(0, 1))
```

---

**Дата**: 2026-02-05  
**Автор**: Kilo Code (Architect Mode)  
**Основа**: статьи С.В. Зыкина [1-3]  
**Статус**: Детальный план, готовый к реализации
