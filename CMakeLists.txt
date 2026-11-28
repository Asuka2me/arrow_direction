cmake_minimum_required(VERSION 3.16)
project(arrow_direction LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/utf-8 /W3)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs photo dnn)

# 核心静态库（供外部 C++ 工程链接调用）
add_library(arrow_direction STATIC
    src/arrow_direction.cpp
)

target_include_directories(arrow_direction PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(arrow_direction PUBLIC
    ${OpenCV_LIBS}
)

# 命令行测试程序
add_executable(arrow_direction_cli
    src/main.cpp
)

target_link_libraries(arrow_direction_cli PRIVATE
    arrow_direction
)

# 数据集调用示例程序
add_executable(dataset_test
    src/dataset_test.cpp
)

target_link_libraries(dataset_test PRIVATE
    arrow_direction
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test.cpp")
    add_executable(test_app test.cpp)
    target_link_libraries(test_app PRIVATE arrow_direction)
endif()