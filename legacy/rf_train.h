#pragma once

#include "dataset.h"
#include <stdbool.h>
#include <stdint.h>

struct rfc_node {

  int feature_idx;
  double threshold;

  struct rfc_node *left;
  struct rfc_node *right;

  double *class_probabilities;

  int is_leaf;
};

typedef struct {

  int feature_idx;
  double threshold;
  double gini;
  bool is_valid;

  rfc_dataset_sample_indices *left_indices;
  rfc_dataset_sample_indices *right_indices;

} rfc_split;

typedef struct {

  struct rfc_node *root;
  uint16_t max_depth;
  uint16_t min_samples_split;
  uint16_t min_samples_leaf;
  uint16_t max_features;

} rfc_tree;

rfc_tree *build_tree(rfc_dataset *dataset, int max_depth, int min_samples_split,
                     int min_samples_leaf, int max_features);
void free_tree(rfc_tree *tree);
// double *calculate_class_probabilites();
//
// double calculate_information_gain();
//
// void find_best_split();
//
// void create_leaf();
//
// double *tree_predict_proba();
// void build_tree(rfc_dataset *dataset,
//                 rfc_dataset_sample_indices *sample_indices, int depth);
