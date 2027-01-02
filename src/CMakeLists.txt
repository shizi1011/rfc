set(TARGET rfc_core)

add_library(${TARGET} 
  rf.c 
  rfc_dataset.c 
  rfc.c 
  rfc_impl.h)

target_include_directories(${TARGET} PUBLIC ${PROJECT_SOURCE_DIR}/include)
