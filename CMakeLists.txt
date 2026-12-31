cmake_minimum_required(VERSION 3.16)
project(graditude LANGUAGES CXX)

add_library(graditude src/value.cpp)
target_include_directories(graditude PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(graditude PUBLIC cxx_std_20)

add_executable(graditude_tests tests/test_value.cpp)
target_link_libraries(graditude_tests PRIVATE graditude)

enable_testing()
add_test(NAME graditude_tests COMMAND graditude_tests)
