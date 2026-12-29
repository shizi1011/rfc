set(TARGET rf_core)

add_library(${TARGET} rf.c)

target_include_directories(${TARGET} PUBLIC ${PROJECT_SOURCE_DIR}/include)
