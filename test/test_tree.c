#include "rfc.h"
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

  rfc_tree tree;

  if (!rfc_tree_init(&tree, dataset.n_features, dataset.n_classes, 4, 2, 1, 0.0,
                     16)) {

    printf("Tree initialization failed.\n");
    return 1;
  }

  if (!rfc_tree_fit(&tree, &dataset)) {
    printf("Tree training failed.\n");
    rfc_tree_free(&tree);
    return 1;
  }

  rfc_tree_print(&tree);

  double *prob = rfc_tree_predict_proba(&tree, dataset.X[0]);
  if (!prob) {
    printf("Tree predict probabilities failed.\n");
    rfc_tree_free(&tree);
    return 1;
  }

  printf("Tree predict probabilities : ");
  for (int i = 0; i < dataset.n_classes; ++i) {
    printf("%f ", prob[i]);
  }

  rfc_tree_free(&tree);
  rfc_dataset_free(&dataset);
  return 0;
}
