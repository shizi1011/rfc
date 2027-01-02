#pragma once

#include "rfc_dataset.h"
#include <stdbool.h>

typedef struct {
  int feature_idx;
  double threshold;

  int left_child;
  int right_child;

  int class_label;
  double *class_prob;
  int is_leaf;

  int n_samples;
  double impurity;
} rfc_treenode;

typedef struct {
  rfc_treenode *nodes;

  int n_nodes;
  int capacity;

  int n_features;
  int n_classes;

  int max_depth;
  int min_samples_split;
  int min_samples_leaf;

  double min_impurity_decrease;
} rfc_tree;

bool rfc_tree_init(rfc_tree *tree, int n_features, int n_classes, int max_depth,
                   int min_samples_split, int min_samples_leaf,
                   double min_impurity_decrease, int initial_capacity);

bool rfc_tree_fit(rfc_tree *tree, const rfc_dataset *dataset);

int rfc_tree_predict(const rfc_tree *tree, const double *x);

double *rfc_tree_predict_proba(const rfc_tree *tree, const double *x);

void rfc_tree_print(const rfc_tree *tree);

void rfc_tree_free(rfc_tree *tree);
