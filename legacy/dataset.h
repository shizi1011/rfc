#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct {

  double **X;
  int *y;

  int n_samples;
  int n_features;
  int n_classes;

} rfc_dataset;

typedef struct {

  int *indices;
  int count;

} rfc_dataset_sample_indices;

typedef struct {

  // int *label;
  int *count;

} rfc_target_class;

// void rfc_dataset_create();
int rfc_dataset_load(rfc_dataset *ds, const char *path, int has_header);
void rfc_dataset_free(rfc_dataset *dataset);
// void rfc_dataset_get_sample();

rfc_target_class *
rfc_get_target_class(const rfc_dataset *dataset,
                     const rfc_dataset_sample_indices *indices);

double calculate_gini(const rfc_dataset *dataset,
                      const rfc_dataset_sample_indices *indices);
