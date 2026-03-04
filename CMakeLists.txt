cmake_minimum_required(VERSION 3.20)
project(CNNfromScratch C)

set(CMAKE_C_STANDARD 11)

set(LIB_SOURCES
        libs/cJSON/cJSON.c
        src/tensor/tensor.c
        src/utils/matrix/matrix.c
        src/utils/config/config.c
        src/utils/mnist_loader/mnist_loader.c
        src/layers/activation/activation.c
)

add_executable(CNNfromScratch
        src/main.c
        ${LIB_SOURCES}
)

target_include_directories(CNNfromScratch PRIVATE
        ${CMAKE_SOURCE_DIR}/libs/cJSON
        ${CMAKE_SOURCE_DIR}/src
)

target_link_libraries(CNNfromScratch m)

enable_testing()

function(add_unity_test name source)
    add_executable(${name}
            ${source}
            libs/Unity/unity.c
            ${LIB_SOURCES}
    )
    target_include_directories(${name} PRIVATE
            ${CMAKE_SOURCE_DIR}/libs/Unity
            ${CMAKE_SOURCE_DIR}/src
    )
    target_link_libraries(${name} m)

    add_test(NAME ${name} COMMAND ${name})
endfunction()

add_unity_test(test_tensor  tests/tensor/test_tensor.c)
add_unity_test(test_matrix  tests/utils/matrix/test_matrix.c)