add_executable(test_dataloader test_dataloader.c)
target_include_directories(test_dataloader PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(test_dataloader PRIVATE rfc_core)
