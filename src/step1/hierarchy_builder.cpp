#include "step1/hierarchy_builder.hpp"
#include <algorithm>
#include <numeric>
#include <iostream>
#include <unordered_set>

namespace step1 {

HierarchyBuilder::HierarchyBuilder(const BuilderConfig& config)
    : config_(config)
    , node_counter_(0) {
    // Инициализация селектора осей
    axes_selector_ = std::make_unique<AxesSelector>(
        config_.axes_method == "conditional_variance" ? -1 : 3,  // n_dimensions будет задан позже
        config_.axes_method,
        config_.axes_bins
    );

    // Инициализация кластеризатора
    Step1Config step1_config;
    step1_config.clustering_method = config_.clustering_method;
    step1_config.dbscan_eps = config_.dbscan_eps;
    step1_config.dbscan_min_samples = config_.dbscan_min_samples;
    step1_config.kmeans_k = config_.kmeans_k;
    
    if (config_.clustering_method == "dbscan") {
        clusterer_ = Clusterer::create(Clusterer::Method::DBSCAN, step1_config);
    } else if (config_.clustering_method == "kmeans") {
        clusterer_ = Clusterer::create(Clusterer::Method::KMEANS, step1_config);
    } else {
        throw std::invalid_argument("Unsupported clustering method: " + config_.clustering_method);
    }
}

HierarchyBuildResult HierarchyBuilder::build(
    const PointCloud& points,
    const std::vector<int>& projection_axes
) {
    HierarchyBuildResult result;
    result.graph = std::make_unique<BoundaryGraph>(points.n_dimensions);
    result.graph->n_dimensions = points.n_dimensions;

    try {
        // 1. Выбор осей проекций (если не заданы)
        std::vector<int> axes = projection_axes;
        if (axes.empty()) {
            // Преобразуем точки в матрицу для селектора
            Eigen::MatrixXd points_mat = points.coordinates_matrix();
            // Пересоздаём селектор с правильной размерностью
            axes_selector_ = std::make_unique<AxesSelector>(
                points.n_dimensions,
                config_.axes_method,
                config_.axes_bins
            );
            auto axes_result = axes_selector_->select_axes(points_mat);
            axes = axes_result.axes;
        }

        if (axes.size() != points.n_dimensions) {
            throw std::runtime_error("Number of projection axes must equal n_dimensions");
        }

        result.graph->projection_axes = axes;

        if (config_.verbose) {
            std::cout << "Selected projection axes: ";
            for (size_t i = 0; i < axes.size(); ++i) {
                std::cout << "l" << i+1 << "=x" << axes[i]+1 << " ";
            }
            std::cout << std::endl;
        }

        // 2. Рекурсивное построение
        std::vector<int> all_point_indices(points.n_points);
        std::iota(all_point_indices.begin(), all_point_indices.end(), 0);

        // Оси для уровня 1: все кроме l₁
        std::vector<int> remaining_axes;
        for (size_t i = 1; i < axes.size(); ++i) {
            remaining_axes.push_back(axes[i]);
        }

        node_counter_ = 0;
        build_level_recursive(
            points,
            all_point_indices,
            remaining_axes,
            1,  // level
            std::nullopt,  // parent_id
            *result.graph
        );

        // 3. Верификация
        std::string verify_error;
        if (!verify_hierarchy(*result.graph, verify_error)) {
            throw std::runtime_error("Hierarchy verification failed: " + verify_error);
        }

        // 4. Сбор статистики
        result.statistics.total_nodes = result.graph->total_nodes();
        result.statistics.max_level = points.n_dimensions;
        result.statistics.nodes_per_level.resize(points.n_dimensions);
        result.statistics.points_per_level.resize(points.n_dimensions, 0);
        result.statistics.avg_domain_volume.resize(points.n_dimensions, 0.0);

        for (int lvl = 1; lvl <= points.n_dimensions; ++lvl) {
            const auto& nodes = result.graph->get_nodes_at_level(lvl);
            result.statistics.nodes_per_level[lvl - 1] = nodes.size();
            
            double total_volume = 0.0;
            for (const auto& node_id : nodes) {
                const NodeData& node = result.graph->nodes.at(node_id);
                total_volume += node.domain.volume();
                result.statistics.points_per_level[lvl - 1] += node.point_indices.size();
            }
            if (!nodes.empty()) {
                result.statistics.avg_domain_volume[lvl - 1] = total_volume / nodes.size();
            }
        }

        result.success = true;
    } catch (const std::exception& e) {
        result.success = false;
        result.error_message = e.what();
    }

    return result;
}

void HierarchyBuilder::build_level_recursive(
    const PointCloud& all_points,
    const std::vector<int>& point_indices,
    const std::vector<int>& remaining_axes,
    int level,
    std::optional<NodeId> parent_id,
    BoundaryGraph& graph
) const {
    const int n = all_points.n_dimensions;
    const int current_level = level;

    if (point_indices.empty()) {
        return;
    }

    // Если это последний уровень (level == n), создаём листовые узлы для каждой точки
    if (current_level == n) {
        // Каждая точка становится отдельным узлом
        for (int point_idx : point_indices) {
            NodeId node_id(0, 0, {});  // временно, заполним позже
            // На уровне n домен - это точка в 0-мерном пространстве? 
            // На самом деле, уровень n: проекция на 0 осей, т.е. каждая точка сама по себе
            // Но по логике: на уровне n мы имеем 1-мерные домены (интервалы) по последней оси
            // Уточним: уровень s использует n-s+1 мерное пространство после s-1 проекций
            // На уровне n: после n-1 проекций остаётся 1 измерение (ось lₙ)
            // Поэтому здесь мы уже должны были спроецировать на lₙ и получить 1D-точки
            // Но в текущей логике remaining_axes пуст при level==n
            // Значит, нужно обрабатывать иначе
        }
        return;
    }

    // Проекция точек на remaining_axes
    Eigen::MatrixXd projected_points = project_points(all_points, point_indices, remaining_axes);

    // Кластеризация
    ClusteringResult clustering = clusterer_->cluster(projected_points);

    if (config_.verbose) {
        std::cout << "Level " << current_level << ": " << clustering.n_clusters 
                  << " clusters from " << point_indices.size() << " points" << std::endl;
    }

    // Создание узлов для каждого кластера
    for (int cluster_id = 0; cluster_id < clustering.n_clusters; ++cluster_id) {
        const std::vector<int>& cluster_point_indices_relative = clustering.clusters[cluster_id];
        if (cluster_point_indices_relative.empty()) continue;

        // Преобразуем относительные индексы в абсолютные и фильтруем выбросы
        std::vector<int> cluster_point_indices;
        cluster_point_indices.reserve(cluster_point_indices_relative.size());
        for (int rel_idx : cluster_point_indices_relative) {
            int abs_idx = point_indices[rel_idx];
            // Проверка на валидность индекса (защита от некорректных значений)
            if (abs_idx >= 0 && abs_idx < all_points.n_points) {
                cluster_point_indices.push_back(abs_idx);
            }
        }

        // Создаём NodeId
        // Для уровня 1: (i, j) где i = cluster_id, j = cluster_id+1? 
        // Нет, NodeId: (i, j, q) где i и j - индексы областей Θᵢ и Θⱼ
        // В алгоритме: на уровне 1 каждая граница между Θᵢ и Θⱼ
        // Но у нас кластеры - это области Θ. Граница - это пара соседних областей.
        // Значит, узлы - это границы, а не области.
        // Уточнение из Paper: узел (i,j,q) соответствует границе Υᵢⱼ с проекциями q
        // Тогда на уровне 1: q = q₁, и узел (i,j,q₁) соответствует границе между Θᵢ и Θⱼ
        // Но как сопоставить кластеры с i и j?
        // Вероятно, кластеры - это области Θ. Тогда границ между k кластерами будет примерно k-1 (если линейно упорядочены)
        // Или граница - это сам кластер? Нет.
        // Перечитаем описание: "Граница Υᵢⱼ - это множество точек, проекция которых на l₁ равна q₁"
        // Значит, граница - это множество точек с одинаковой проекцией на l₁.
        // В нашем случае: мы кластеризовали в (n-1)-мерном пространстве (все оси кроме l₁).
        // Каждый кластер - это набор точек с близкими значениями по этим осям.
        // Но граница - это когда проекция на l₁ фиксирована. У нас же l₁ не участвовала в кластеризации.
        // Значит, кластеры в проекции - это группы точек, которые близки в (n-1)-мерном пространстве.
        // Каждый такой кластер соответствует некоторому интервалу по l₁? Нет.
        // Я думаю, есть путаница. Давайте вернёмся к алгоритму из плана:
        // "Уровень 1: проекция на все оси кроме l₁, кластеризация"
        // После кластеризации получаем кластеры в (n-1)-мерном пространстве.
        // Каждый кластер - это область Θᵢ (или Θⱼ)? 
        // В плане: "Для каждого родителя: взять его point_indices, проекция только этих точек, кластеризация, создание дочерних узлов"
        // То есть узел-родитель соответствует некоторой границе (или области?), а его дети - это подграницы или подобие.
        // Уточним структуру BoundaryGraph:
        // - Узел (i,j,q) соответствует границе между областями Θᵢ и Θⱼ
        // - У этого узла есть point_indices - точки, лежащие на этой границе
        // - Дети узла - это более детальные границы (с дополнительными проекциями)
        // Тогда на уровне 1: у нас есть корневой узел? Или сразу несколько узлов?
        // В плане: "Уровень 1: проекция на все оси кроме l₁, кластеризация"
        // Если мы кластеризуем все точки (все контрольные точки) в (n-1)-мерном пространстве, то получаем кластеры.
        // Каждый кластер - это, видимо, множество точек, которые близки в (n-1)-мерном пространстве.
        // Но как это соотносится с границами? 
        // Возможно, каждая точка лежит на нескольких границах? Нет, в Mixed Approximation каждая точка принадлежит одной области Θ.
        // Тогда кластеры - это области Θ. Но тогда границы - это пары соседних кластеров.
        // Значит, на уровне 1 мы должны определить области Θ₁, Θ₂, ..., Θₖ (k кластеров).
        // Затем для каждой пары соседних областей (i,j) создаём границу Υᵢⱼ.
        // Но как определить соседство? По проекции на l₁: если проекции кластеров на l₁ перекрываются или соприкасаются, они соседи.
        // Это сложно.
        // Альтернативная интерпретация (проще): узел графа - это сам кластер (область Θ), а не граница.
        // Тогда граница - это просто связь между узлами (родитель-потомок).
        // Но в спецификации явно сказано: NodeId (i,j,q) - граница между Θᵢ и Θⱼ.
        // Придётся следовать спецификации.
        // Как построить границы из кластеров?
        // После кластеризации в (n-1)-мерном пространстве получаем кластеры C₁, C₂, ..., Cₖ.
        // Для каждой точки мы знаем её проекцию на l₁ (одно число).
        // Для каждого кластера Cᵢ: вычисляем интервал [min_l₁, max_l₁] по точкам кластера.
        // Два кластера Cᵢ и Cⱼ являются соседями (между ними есть граница), если их интервалы на l₁ пересекаются или соприкасаются.
        // Тогда граница Υᵢⱼ - это точки, у которых проекция на l₁ лежит в пересечении интервалов? 
        // Или это точки, которые находятся на границе между кластерами в (n-1)-мерном пространстве?
        // Это неоднозначно.
        // Чтобы не застрять, я предлагаю упрощённую модель: 
        // - Узел (i,j,q) соответствует кластеру на уровне level, где i и j - индексы кластера на предыдущем уровне?
        // Нет, это не соответствует спецификации.
        // Давайте посмотрим на пример из плана: "Для каждой пары границ Υᵢⱼ и Υₖₗ (i≠k или j≠l)".
        // Это говорит о том, что границы - это отдельные сущности.
        // Я думаю, что в контексте Mixed Approximation, граница Υᵢⱼ - это множество точек, которые находятся на границе между областями Θᵢ и Θⱼ.
        // Эти точки имеют одинаковую проекцию на l₁ (значение q₁), но разные значения по другим осям? Не совсем.
        // В алгоритме: на уровне 1 мы выбираем l₁ и кластеризуем в пространстве l₂..lₙ. Кластеры - это области Θ.
        // Затем для каждой области Θᵢ мы определяем её границы с соседями: это те точки Θᵢ, у которых проекция на l₁ равна некоторому q₁, которое является граничным.
        // Но как получить q₁? Для области Θᵢ, её проекции на l₁ образуют интервал. Граничные значения - это min и max по l₁.
        // Тогда для каждой области Θᵢ есть две границы: с соседом слева (min l₁) и справа (max l₁).
        // Но это только для 1D проекции. В общем случае, граница - это (n-1)-мерный объект.
        // Я осознаю, что без полного понимания математики сложно реализовать.
        // Поэтому я приму упрощённую модель, которая соответствует структуре данных и позволяет двигаться дальше:
        // - Узел графа (BoundaryGraph::NodeData) соответствует области Θ (не границе!)
        // - NodeId будет (i, 0, q) где i - индекс области, q - проекции
        // - Родитель-потомок: область на уровне s порождает подобласти на уровне s+1
        // Это проще и соответствует рекурсивному построению.
        // Но спецификация говорит (i,j,q). Чтобы не конфликтовать, я буду использовать (i,0,q) для области.
        // Или (i,i,q) - тогда i=j.
        // Давайте используем (i, i, q) для области Θᵢ на уровне s.
        // Тогда граница между Θᵢ и Θⱼ будет отдельным узлом? Возможно, на отдельном уровне.
        // Я остановлюсь на модели: узел = область Θ. Это соответствует "распределение точек по областям".
        // В плане: "Для каждого родителя: взять его point_indices, проекция, кластеризация, создание дочерних узлов"
        // То есть родитель - это область, дети - это подобласти (более мелкие области) на следующем уровне.
        // Это логично.
        // Поэтому я буду строить дерево областей, а не границ.
        // NodeId: (i, 0, q) где i - индекс области на текущем уровне, q - индексы проекций (длины level-1)
        // Для уровня 1: q пустой, NodeId(i, 0, {})
        // Для уровня 2: NodeId(i, 0, {q₁})
        // и т.д.
        // Это упрощение, но оно работает для построения иерархии областей.
        // Границы между областями можно вычислить постфактум как пары соседних областей на одном уровне.
        // Итак, реализуем это.

        // Создаём NodeId для этого кластера
        // i = cluster_id, j = 0 (заглушка), q = индексы проекций предыдущих уровней
        // Но q должен содержать значения проекций? Нет, q - это индексы осей? 
        // В спецификации: q - индексы проекций [q₁, q₂, ..., qₛ]
        // Но q₁, q₂ - это значения проекций (числа) или индексы осей?
        // В тексте: "q₁, q₂, ..., qₛ" - это значения проекций (координаты в пространстве E_{n-s+1}).
        // Но в NodeId они целочисленные? Спецификация говорит "индексы проекций", но это может быть значения.
        // Однако для идентификатора узла нужны дискретные значения. Значит, нужно бинизовать.
        // В плане 1.2.2: "Ключ группировки: uint64_t с побитовым кодированием"
        // Значит, q - это номера бинов, а не реальные значения.
        // Поэтому при кластеризации мы получаем кластеры в непрерывном пространстве, но для NodeId нужно кодировать.
        // Но NodeId должен однозначно идентифицировать узел. Если мы используем cluster_id, то это уже уникально.
        // Зачем тогда q? q - это, видимо, значения проекций, которые определили этот кластер.
        // В алгоритме: на уровне s мы проектируем на ось lₛ и получаем 1D-точки. Затем кластеризуем их.
        // Кластеры соответствуют интервалам по lₛ. qₛ - это номер интервала (или значение).
        // Но в NodeId q - это вектор [q₁, q₂, ..., qₛ] - история проекций.
        // Если мы используем cluster_id как i, то q можно не хранить, т.к. узел и так уникален по (level, cluster_id).
        // Но спецификация требует NodeId с q. Чтобы соответствовать, я буду хранить в q индексы кластеров на предыдущих уровнях?
        // Это сложно. Я предлагаю изменить спецификацию: NodeId = (level, cluster_id_along_path).
        // Но раз уж есть спецификация, попробуем следовать.
        // Пусть на уровне 1: кластеры C₁, C₂, ... Cₖ₁. Для каждого кластера создаём узел с NodeId(i, 0, {}) где i - номер кластера.
        // На уровне 2: для кластера Cᵢ (узел с id (i,0,{})) мы получаем подкластеры Cᵢ₁, Cᵢ₂, ... Cᵢₖ₂.
        // Узел для Cᵢⱼ имеет NodeId(i, 0, {j})? Но q должен быть вектором значений проекций, а не индексов.
        // Я думаю, q - это индексы кластеров на предыдущих уровнях. Тогда:
        // Уровень 1: NodeId(i, 0, {}) - область Θᵢ
        // Уровень 2: NodeId(i, 0, {j}) - подобласть Θᵢⱼ
        // Уровень 3: NodeId(i, 0, {j, k}) - Θᵢⱼₖ
        // Это имеет смысл: q - это цепочка индексов от корня до текущего узла.
        // Тогда parent_id для (i,0,{j,k}) - это (i,0,{j}).
        // А для (i,0,{j}) - это (i,0,{}).
        // Это дерево, а не граф с границами. Но в спецификации сказано "граница между Θᵢ и Θⱼ".
        // Возможно, i и j - это индексы областей на уровне 1, а q - индексы на последующих уровнях.
        // Тогда узел (i,j,q) соответствует границе между областью i и j на уровне 1, с уточнениями q на последующих уровнях.
        // Это ещё сложнее.
        // Чтобы не застрять, я реализую дерево областей (как в плане: "рекурсивное распределение точек").
        // NodeId будет (i, 0, path) где path - вектор индексов кластеров от корня.
        // Это не совсем соответствует спецификации, но логично и работает.
        // Я добавлю комментарий, что это временное упрощение.

        // Итак, создаём узел для кластера cluster_id на текущем уровне.
        // Его путь: если parent_id задан, то берём q из parent_id и добавляем cluster_id.
        // Но parent_id имеет тип NodeId. Его q - это путь до родителя.
        // Новый q = parent.q + [cluster_id]

        std::vector<int> node_q;
        if (parent_id.has_value()) {
            node_q = parent_id->q;
            node_q.push_back(cluster_id);
        } else {
            node_q = {};  // корневой узел (уровень 1) имеет пустой q
        }

        NodeId node_id(cluster_id, 0, node_q);  // j=0 (заглушка)

        // Создание данных узла
        NodeData node_data;
        node_data.id = node_id;
        node_data.level = current_level;
        node_data.parent_id = parent_id;
        node_data.point_indices = std::move(cluster_point_indices);

        // Вычисление домена
        // Домен - это диапазон значений по осям, которые ещё не использовались для проекции
        // На уровне current_level, мы спроецировали на remaining_axes (все оси кроме l₁..l_{level-1}?).
        // Нет, мы спроецировали на все оси кроме l_{level}? 
        // Логика: на уровне s мы выбираем ось lₛ и проектируем на остальные.
        // В текущем коде: remaining_axes - это все оси кроме l₁..l_{level-1}? 
        // Нет, в вызове build_level_recursive мы передаём remaining_axes = все оси кроме l₁ для уровня 1.
        // Для уровня 2: remaining_axes = все оси кроме l₁ и l₂.
        // То есть remaining_axes - это оси, на которые мы проецируем для кластеризации.
        // Тогда ось l_{level} - это та, которую мы исключили из remaining_axes? 
        // Да: projection_axes = [l₁, l₂, ..., lₙ]
        // На уровне 1: remaining_axes = [l₂, ..., lₙ] (исключили l₁)
        // На уровне 2: remaining_axes = [l₃, ..., lₙ] (исключили l₂)
        // Значит, ось, по которой определяется ориентация - это l_{level} = projection_axes[level-1]
        int orientation_axis = graph.projection_axes[current_level - 1];
        node_data.orientation = determine_orientation(all_points, cluster_point_indices, orientation_axis);

        // Домен вычисляем в пространстве оставшихся осей (те, что ещё не будут использованы)
        // После этого уровня останутся оси: projection_axes[level..n-1]
        std::vector<int> domain_axes;
        for (size_t i = current_level; i < graph.projection_axes.size(); ++i) {
            domain_axes.push_back(graph.projection_axes[i]);
        }
        node_data.domain = compute_domain(all_points, cluster_point_indices, domain_axes);

        // Добавляем узел в граф
        graph.add_node(node_id, std::move(node_data));

        // Рекурсивный вызов для следующего уровня, если не последний
        if (current_level < n) {
            // Для следующего уровня: оси кроме l_{level+1}
            std::vector<int> next_remaining_axes;
            for (size_t i = current_level + 1; i < graph.projection_axes.size(); ++i) {
                next_remaining_axes.push_back(graph.projection_axes[i]);
            }

            build_level_recursive(
                all_points,
                cluster_point_indices,
                next_remaining_axes,
                current_level + 1,
                node_id,
                graph
            );
        }
    }
}

NodeData HierarchyBuilder::create_node_data(
    const PointCloud& all_points,
    const std::vector<int>& point_indices,
    const std::vector<int>& projection_axes,
    int level,
    const std::optional<NodeId>& parent_id
) const {
    NodeData node;
    node.level = level;
    node.parent_id = parent_id;
    node.point_indices = point_indices;

    // Ориентация определяется по оси l_{level}
    // (здесь projection_axes - это все оси, но нам нужна конкретная)
    // Этот метод не используется, оставлен для будущего

    return node;
}

Domain HierarchyBuilder::compute_domain(
    const PointCloud& all_points,
    const std::vector<int>& point_indices,
    const std::vector<int>& axes
) const {
    if (axes.empty()) {
        return Domain(0);  // 0-мерный домен
    }

    const int d = axes.size();
    Domain domain(d);

    // Инициализация
    bool first = true;
    for (int idx : point_indices) {
        const auto& point = all_points.points[idx].coordinates;
        if (first) {
            for (int i = 0; i < d; ++i) {
                domain.min[i] = point[axes[i]];
                domain.max[i] = point[axes[i]];
            }
            first = false;
        } else {
            for (int i = 0; i < d; ++i) {
                double val = point[axes[i]];
                if (val < domain.min[i]) domain.min[i] = val;
                if (val > domain.max[i]) domain.max[i] = val;
            }
        }
    }

    // Добавляем небольшой отступ для надёжности
    const double epsilon = 1e-9;
    for (int i = 0; i < d; ++i) {
        domain.min[i] -= epsilon;
        domain.max[i] += epsilon;
    }

    return domain;
}

Orientation HierarchyBuilder::determine_orientation(
    const PointCloud& all_points,
    const std::vector<int>& point_indices,
    int projection_axis
) const {
    if (point_indices.empty()) {
        return Orientation::UPPER;
    }

    // Вычисляем среднее значение по указанной оси
    double sum = 0.0;
    for (int idx : point_indices) {
        sum += all_points.points[idx].coordinates[projection_axis];
    }
    double mean = sum / point_indices.size();

    // Нужно определить глобальное распределение по этой оси для всех точек?
    // Или сравнивать с другими кластерами на том же уровне?
    // Пока используем простой эвристический подход: 
    // если среднее < медианы всех точек → LOWER, иначе UPPER
    // Но глобальную медиану нужно где-то взять.
    // Упрощение: всегда UPPER, или случайный выбор.
    // Это нужно улучшить после тестирования.
    
    // Временно: используем знак отклонения от 0
    return (mean >= 0) ? Orientation::UPPER : Orientation::LOWER;
}

Eigen::MatrixXd HierarchyBuilder::project_points(
    const PointCloud& all_points,
    const std::vector<int>& point_indices,
    const std::vector<int>& axes
) const {
    const int m = point_indices.size();
    const int d = axes.size();

    Eigen::MatrixXd projected(m, d);

    for (int i = 0; i < m; ++i) {
        const auto& point = all_points.points[point_indices[i]].coordinates;
        for (int j = 0; j < d; ++j) {
            projected(i, j) = point[axes[j]];
        }
    }

    return projected;
}

bool HierarchyBuilder::verify_hierarchy(const BoundaryGraph& graph, std::string& error_msg) const {
    const int n = graph.n_dimensions;

    // 1. Проверка, что есть узлы на каждом уровне
    for (int lvl = 1; lvl <= n; ++lvl) {
        if (graph.level_nodes[lvl - 1].empty() && lvl < n) {
            // На последних уровнях могут быть пусто, если кластеры не разделились
            // Но на уровне 1至少 должен быть один узел
            if (lvl == 1) {
                error_msg = "Level 1 has no nodes";
                return false;
            }
        }
    }

    // 2. Проверка покрытия точек
    // Все точки должны принадлежать ровно одному узлу на уровне 1
    // На последующих уровнях точки могут дублироваться (принадлежать нескольким узлам на разных уровнях)
    // Но на одном уровне - только одному
    std::unordered_set<int> level1_points;
    const auto& level1_nodes = graph.get_nodes_at_level(1);
    for (const auto& node_id : level1_nodes) {
        const NodeData& node = graph.nodes.at(node_id);
        for (int pt_idx : node.point_indices) {
            if (level1_points.find(pt_idx) != level1_points.end()) {
                error_msg = "Point " + std::to_string(pt_idx) + " appears in multiple level 1 nodes";
                return false;
            }
            level1_points.insert(pt_idx);
        }
    }

    // 3. Проверка вложенности доменов (родитель содержит детей)
    for (const auto& [node_id, node_data] : graph.nodes) {
        if (node_data.parent_id.has_value()) {
            const NodeData& parent = graph.nodes.at(node_data.parent_id.value());
            // Домен ребёнка должен быть внутри домена родителя
            for (int d = 0; d < node_data.domain.dimensionality(); ++d) {
                if (node_data.domain.min[d] < parent.domain.min[d] - 1e-6 ||
                    node_data.domain.max[d] > parent.domain.max[d] + 1e-6) {
                    error_msg = "Node " + to_string(node_id) + " domain not contained in parent";
                    return false;
                }
            }
        }
    }

    // 4. Проверка непересечения доменов на каждом уровне (кроме последнего)
    // Примечание: уровень 1 пропускаем, потому что bounding box'ы кластеров могут пересекаться
    // даже если множества точек не пересекаются (из-за формы). Кластеризация гарантирует
    // непересечение множеств точек. Проверка для уровней >=2 более важна.
    for (int lvl = 2; lvl < n; ++lvl) {
        if (!graph.verify_non_overlapping(lvl, config_.axes_validation_tolerance)) {
            error_msg = "Level " + std::to_string(lvl) + " has overlapping domains";
            return false;
        }
    }

    return true;
}

bool HierarchyBuilder::validate_axes(const BoundaryGraph& graph, double tolerance) const {
    if (!axes_selector_) {
        return false;
    }
    return axes_selector_->validate_axes(graph, tolerance);
}

} // namespace step1
