cmake_minimum_required(VERSION 3.18)
project(MixedApproximationDataLoader LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# CUDA Support (Optional)
option(USE_CUDA "Enable CUDA support" OFF)
if(USE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    message(STATUS "CUDA Enabled: Version ${CUDAToolkit_VERSION}")
    message(STATUS "CUDA Compiler: ${CMAKE_CUDA_COMPILER}")
else()
    message(STATUS "CUDA Disabled (use -DUSE_CUDA=ON to enable)")
endif()

# Find Eigen3
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# yaml-cpp
find_package(yaml-cpp REQUIRED)

# nlohmann_json (header-only)
find_package(nlohmann_json 3.2.0 REQUIRED)

# spdlog (logging, optional)
option(USE_SPDLOG "Use spdlog for logging" OFF)
find_package(spdlog QUIET)
if(USE_SPDLOG AND spdlog_FOUND)
    add_definitions(-DUSE_SPDLOG)
endif()

# ============================================================================
# CUDA Compiler Flags
# ============================================================================
if(USE_CUDA)
    # Prefer system libstdc++ over miniconda's
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -L/usr/lib/x86_64-linux-gnu -L/usr/lib/wsl/lib")
    
    # WSL2 CUDA requires special library path
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -L/usr/lib/wsl/lib")
    
    # NVCC flags
    set(CUDA_NVCC_FLAGS
        ${CUDA_NVCC_FLAGS}
        -O3
        -use_fast_math
        -Xcompiler -Wall,-Wextra
    )
    
    # Auto-detect compute capability
    if(CUDA_VERSION VERSION_GREATER_EQUAL 11.0)
        # Add sm_70 for Volta+ (GTX 1080, Tesla V100, etc.)
        list(APPEND CUDA_NVCC_FLAGS -gencode arch=compute_70,code=sm_70)
    endif()
    if(CUDA_VERSION VERSION_GREATER_EQUAL 11.8)
        # Add sm_80 for Ampere+ (RTX 3000, A100, etc.)
        list(APPEND CUDA_NVCC_FLAGS -gencode arch=compute_80,code=sm_80)
    endif()
    
    # Fallback for older GPUs
    list(APPEND CUDA_NVCC_FLAGS -gencode arch=compute_61,code=sm_61)
    
    message(STATUS "NVCC Flags: ${CUDA_NVCC_FLAGS}")
endif()

# ============================================================================
# Main Executable
# ============================================================================
add_executable(load_data
    src/main.cpp
    src/data_loading/input_data_loader.cpp
    src/data_loading/config_parser.cpp
    src/data_loading/json_parser.cpp
    src/data_loading/data_validator.cpp
    src/data_loading/outlier_remover.cpp
    src/data_loading/data_preprocessor.cpp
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

# ============================================================================
# CUDA Main Executable (Optional)
# ============================================================================
if(USE_CUDA)
    add_executable(load_data_cuda
        src/cuda/cuda_validator.cu
        src/cuda/cuda_outlier_remover.cu
        src/cuda/cuda_kernels_impl.cu
        src/cuda/cuda_preprocessor.cu
        src/main.cpp
        src/data_loading/input_data_loader.cpp
        src/data_loading/config_parser.cpp
        src/data_loading/json_parser.cpp
        src/data_loading/data_validator.cpp
        src/data_loading/outlier_remover.cpp
        src/data_loading/data_preprocessor.cpp
        src/utils/logger.cpp
        src/step1/axes_selector.cpp
        src/step1/clustering.cpp
        src/step1/hierarchy_builder.cpp
        src/step1/step1_pipeline.cpp
    )
    set_target_properties(load_data_cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
    )
    target_include_directories(load_data_cuda PRIVATE
        ${EIGEN3_INCLUDE_DIR}
        ${YAML_CPP_INCLUDE_DIR}
        ${NLHMANN_JSON_INCLUDE_DIR}
        ${CUDAToolkit_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda
    )
    target_link_libraries(load_data_cuda PRIVATE
        Eigen3::Eigen
        yaml-cpp
        nlohmann_json::nlohmann_json
        CUDA::cublas
        CUDA::cudart
    )
endif()

# ============================================================================
# Standalone Test Executable (without Google Test)
# ============================================================================
add_executable(step1_test
    tests/step1_standalone_test.cpp
    src/step1/axes_selector.cpp
    src/step1/clustering.cpp
    src/step1/hierarchy_builder.cpp
    src/step1/step1_pipeline.cpp
    src/utils/logger.cpp
    src/data_loading/data_validator.cpp
    src/data_loading/outlier_remover.cpp
    src/data_loading/data_preprocessor.cpp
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

# ============================================================================
# Google Tests
# ============================================================================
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
            tests/test_outlier_remover.cpp
            tests/test_data_preprocessor.cpp
            tests/test_utils.cpp
            tests/main.cpp
            src/data_loading/input_data_loader.cpp
            src/data_loading/config_parser.cpp
            src/data_loading/json_parser.cpp
            src/data_loading/data_validator.cpp
            src/data_loading/outlier_remover.cpp
            src/data_loading/data_preprocessor.cpp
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

# ============================================================================
# CUDA Tests
# ============================================================================
if(USE_CUDA AND BUILD_TESTS AND GTest_FOUND)
    add_executable(test_cuda_kernels
        tests/test_cuda_kernels.cu
        tests/test_cuda_preprocessor_integration.cpp
        tests/test_utils.cpp
        src/cuda/cuda_validator.cu
        src/cuda/cuda_outlier_remover.cu
        src/cuda/cuda_kernels_impl.cu
        src/cuda/cuda_preprocessor.cu
        src/data_loading/input_data_loader.cpp
        src/data_loading/config_parser.cpp
        src/data_loading/json_parser.cpp
        src/data_loading/data_validator.cpp
        src/data_loading/outlier_remover.cpp
        src/data_loading/data_preprocessor.cpp
        src/utils/logger.cpp
    )
    set_target_properties(test_cuda_kernels PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
    )
    target_include_directories(test_cuda_kernels PRIVATE
        ${GTEST_INCLUDE_DIRS}
        ${CUDAToolkit_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda
    )
    target_link_libraries(test_cuda_kernels PRIVATE
        ${GTEST_LIBRARIES}
        Eigen3::Eigen
        yaml-cpp
        nlohmann_json::nlohmann_json
        gtest_main
        CUDA::cublas
        CUDA::cudart
    )
    add_test(NAME CudaKernelsTest COMMAND test_cuda_kernels)
endif()

# ============================================================================
# Installation
# ============================================================================
install(TARGETS load_data DESTINATION bin)
