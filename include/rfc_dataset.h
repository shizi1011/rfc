#pragma once

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>

typedef struct {
  double **X; // Row-major feature matrix
  int *y;     // Encoded labels: 0 ... n_classes-1

  int n_samples;
  int n_features;
  int n_classes;
} rfc_dataset;

bool rfc_dataset_load(rfc_dataset *dataset, const char *path, int has_header);
void rfc_dataset_print_sample(const rfc_dataset *dataset, int max_rows);
void rfc_dataset_free(rfc_dataset *dataset);
