cmake_minimum_required(VERSION 3.10)

project(rfc C)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(src)
add_subdirectory(test)

add_executable(main main.c)

target_link_libraries(main PRIVATE rfc_core)
