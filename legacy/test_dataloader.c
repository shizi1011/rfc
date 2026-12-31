#include "dataset.h"
#include "rf_train.h"
#include <stdio.h>
#include <stdlib.h>

#ifndef DATA_DIR
#define DATA_DIR "data"
#endif

static void print_dataset_sample(const rfc_dataset *ds, int max_rows) {
  int rows = ds->n_samples < max_rows ? ds->n_samples : max_rows;
  printf("Showing first %d of %d samples (%d features, %d classes):\n", rows,
         ds->n_samples, ds->n_features, ds->n_classes);

  for (int i = 0; i < rows; ++i) {
    printf("  [%d] X = [", i);
    for (int j = 0; j < ds->n_features; ++j) {
      if (j > 0)
        printf(", ");
      printf("%.4f", ds->X[i][j]);
    }
    printf("] -> y = %d\n", ds->y[i]);
  }
}

int main(void) {
  rfc_dataset ds = {0};
  if (rfc_dataset_load(&ds, DATA_DIR "/engine_fault_detection_dataset.csv",
                       1) == 0) {
    printf("Loaded %d samples, %d features, %d classes\n", ds.n_samples,
           ds.n_features, ds.n_classes);

    print_dataset_sample(&ds, 10);
  }

  // rfc_dataset_sample_indices indices = {0};
  // indices.count = 5;
  // indices.indices = malloc(5 * sizeof(int));
  // {
  //   indices.indices[0] = 1;
  //   indices.indices[1] = 3;
  //   indices.indices[2] = 4;
  //   indices.indices[3] = 5;
  //   indices.indices[4] = 8;
  // }
  //
  // rfc_target_class *taget_class = rfc_get_target_class(&ds, &indices);
  //
  // for (int i = 0; i < ds.n_classes; ++i) {
  //
  //   printf("label %d : %d\n", i, taget_class->count[i]);
  // }
  //
  // double gini_idx = calculate_gini(&ds, &indices);
  // printf("Gini index of subset of data :%f\n", gini_idx);
  //
  // free(taget_class);

  rfc_tree *tree = build_tree(&ds, 4, 5, 2, 5);
  if (tree)
    printf("Successfully built the decision tree !\n");

  free_tree(tree);

  rfc_dataset_free(&ds);
  return 0;
}
