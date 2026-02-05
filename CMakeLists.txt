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
option(USE_SPDLOG "Use spdlog for logging" OFF)
find_package(spdlog QUIET)
if(USE_SPDLOG AND spdlog_FOUND)
    add_definitions(-DUSE_SPDLOG)
endif()

# Добавление исполняемого файла
add_executable(load_data
    src/main.cpp
    src/data_loading/input_data_loader.cpp
    src/data_loading/config_parser.cpp
    src/data_loading/json_parser.cpp
    src/data_loading/data_validator.cpp
    src/utils/logger.cpp
    src/step1/axes_selector.cpp
    src/step1/clustering.cpp
    src/step1/hierarchy_builder.cpp
    src/step1/step1_pipeline.cpp
)

target_include_directories(load_data PRIVATE
    ${EIGEN3_INCLUDE_DIR}
    ${YAML_CPP_INCLUDE_DIR}
    ${NLHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(load_data PRIVATE
    Eigen3::Eigen
    yaml-cpp
    nlohmann_json::nlohmann_json
)

if(USE_SPDLOG AND spdlog_FOUND)
    target_link_libraries(load_data PRIVATE spdlog::spdlog)
    target_compile_definitions(load_data PRIVATE USE_SPDLOG)
endif()

# Отдельный тестовый исполняемый файл для Step 1 (без Google Test)
add_executable(step1_test
    tests/step1_standalone_test.cpp
    src/step1/axes_selector.cpp
    src/step1/clustering.cpp
    src/step1/hierarchy_builder.cpp
    src/step1/step1_pipeline.cpp
    src/utils/logger.cpp
)
target_include_directories(step1_test PRIVATE
    ${EIGEN3_INCLUDE_DIR}
    ${YAML_CPP_INCLUDE_DIR}
    ${NLHMANN_JSON_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(step1_test PRIVATE
    Eigen3::Eigen
    yaml-cpp
    nlohmann_json::nlohmann_json
)

# Тесты (если Google Test доступен)
option(BUILD_TESTS "Build tests" ON)
if(BUILD_TESTS)
    find_package(GTest QUIET)
    if(GTest_FOUND)
        enable_testing()
        add_executable(run_tests
            tests/test_config_parser.cpp
            tests/test_csv_parser.cpp
            tests/test_data_validator.cpp
            tests/test_input_data_loader.cpp
            tests/test_json_parser.cpp
            tests/test_utils.cpp
            tests/main.cpp
            src/data_loading/input_data_loader.cpp
            src/data_loading/config_parser.cpp
            src/data_loading/json_parser.cpp
            src/data_loading/data_validator.cpp
            src/utils/logger.cpp
        )
        target_include_directories(run_tests PRIVATE
            ${GTEST_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(run_tests PRIVATE
            ${GTEST_LIBRARIES}
            Eigen3::Eigen
            yaml-cpp
            nlohmann_json::nlohmann_json
            gtest_main
        )
        add_test(NAME AllTests COMMAND run_tests)
    endif()
endif()

# Установка (опционально)
install(TARGETS load_data DESTINATION bin)
