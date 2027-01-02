add_executable(test_dataloader test_dataloader.c)
add_executable(test_tree test_tree.c)

target_include_directories(test_dataloader PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_include_directories(test_tree PRIVATE ${PROJECT_SOURCE_DIR}/include)

target_link_libraries(test_dataloader PRIVATE rfc_core)
target_link_libraries(test_tree PRIVATE rfc_core)
