# CMake generated Testfile for 
# Source directory: /home/nikita/projects/papers
# Build directory: /home/nikita/projects/papers/build
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(AllTests "/home/nikita/projects/papers/build/run_tests")
set_tests_properties(AllTests PROPERTIES  _BACKTRACE_TRIPLES "/home/nikita/projects/papers/CMakeLists.txt;208;add_test;/home/nikita/projects/papers/CMakeLists.txt;0;")
add_test(CudaKernelsTest "/home/nikita/projects/papers/build/test_cuda_kernels")
set_tests_properties(CudaKernelsTest PROPERTIES  _BACKTRACE_TRIPLES "/home/nikita/projects/papers/CMakeLists.txt;250;add_test;/home/nikita/projects/papers/CMakeLists.txt;0;")
