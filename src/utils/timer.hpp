#pragma once

#include <chrono>

/**
 * @brief Простой таймер для измерения времени выполнения
 */
class Timer {
public:
    using clock = std::chrono::steady_clock;
    using time_point = std::chrono::steady_clock::time_point;

    /**
     * @brief Сброс таймера в текущее время
     */
    void reset() {
        start_time_ = clock::now();
    }

    /**
     * @brief Получение времени с момента сброса в миллисекундах
     */
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(
            clock::now() - start_time_
        ).count();
    }

    /**
     * @brief Получение текущего времени
     */
    time_point now() {
        return clock::now();
    }

private:
    time_point start_time_;
};
