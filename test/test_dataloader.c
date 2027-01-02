#include "rfc_dataset.h"

#include <stdio.h>

#ifndef DATA_DIR
#define DATA_DIR "data"
#endif

int main() {

  rfc_dataset dataset = {0};

  if (!rfc_dataset_load(&dataset,
                        DATA_DIR "/engine_fault_detection_dataset.csv", 1)) {
    printf("Cannot load dataset properly !\n");
    return 1;
  }
  printf("Loaded %d samples, %d features, %d classes\n", dataset.n_samples,
         dataset.n_features, dataset.n_classes);

  rfc_dataset_print_sample(&dataset, 10);

  rfc_dataset_free(&dataset);
  return 0;
}
