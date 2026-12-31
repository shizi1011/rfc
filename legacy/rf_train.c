#include "rf_train.h"
#include "dataset.h"

#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

static bool should_stop_splitting(rfc_tree *tree, rfc_dataset *dataset,
                                  rfc_dataset_sample_indices *indices,
                                  int depth) {

  if (depth >= tree->max_depth)
    return true;

  if (indices->count < tree->min_samples_split)
    return true;

  rfc_target_class *target_class = rfc_get_target_class(dataset, indices);

  if (!target_class)
    return true;

  bool pure = false;

  for (int i = 0; i < dataset->n_classes; ++i) {
    if (target_class->count[i] == indices->count) {
      pure = true;
      break;
    }
  }

  free(target_class->count);
  free(target_class);

  return pure;
}

static int *random_select(int number, int max_number) {
  if (max_number > number || max_number <= 0) {
    return NULL;
  }

  int *pool = malloc(number * sizeof(int));
  if (pool == NULL)
    return NULL;

  // Initialize the range: 0 to number - 1
  for (int i = 0; i < number; i++) {
    pool[i] = i;
  }

  // Partial Fisher-Yates shuffle to pick max_number elements
  for (int i = 0; i < max_number; i++) {
    int j = i + rand() % (number - i);

    // Swap pool[i] and pool[j]
    int temp = pool[i];
    pool[i] = pool[j];
    pool[j] = temp;
  }
  return pool;
}

static int cmp_double(const void *a, const void *b) {
  double da = *(const double *)a;
  double db = *(const double *)b;
  if (da < db)
    return -1;
  if (da > db)
    return 1;
  return 0;
}

static int clamp_max_features(const rfc_tree *tree, int n_features) {
  if (n_features <= 0)
    return 0;
  int k = (int)tree->max_features;
  if (k <= 0 || k > n_features) {
    return n_features;
  }
  return k;
}

static rfc_dataset_sample_indices *init_indices(rfc_dataset *dataset) {

  rfc_dataset_sample_indices *indices = malloc(sizeof(*indices));
  if (!indices)
    return NULL;

  indices->count = dataset->n_samples;
  indices->indices = malloc(indices->count * sizeof(int));

  if (!indices->indices) {
    free(indices);
    return NULL;
  }

  for (int i = 0; i < dataset->n_samples; ++i) {
    indices->indices[i] = i;
  }

  return indices;
}

static void free_sample_indices(rfc_dataset_sample_indices *sub) {
  if (!sub)
    return;
  free(sub->indices);
  free(sub);
}

static rfc_dataset_sample_indices *dup_sample_indices(const int *src,
                                                      int count) {
  rfc_dataset_sample_indices *sub = malloc(sizeof(*sub));
  if (!sub)
    return NULL;

  sub->count = count;
  if (count > 0) {
    sub->indices = malloc((size_t)count * sizeof(int));
    if (!sub->indices) {
      free(sub);
      return NULL;
    }
    memcpy(sub->indices, src, (size_t)count * sizeof(int));
  } else {
    sub->indices = NULL;
  }
  return sub;
}

static rfc_split
rfc_split_find_best_split(const rfc_tree *tree, const rfc_dataset *dataset,
                          const rfc_dataset_sample_indices *indices) {

  rfc_split best = {.feature_idx = -1,
                    .threshold = 0.0,
                    .gini = 2.0, /* strictly larger than max Gini (1.0) */
                    .is_valid = false,
                    .left_indices = NULL,
                    .right_indices = NULL};

  if (!tree || !dataset || !indices || indices->count < 2 ||
      dataset->n_features <= 0) {
    return best;
  }

  int n = indices->count;
  int k_features = clamp_max_features(tree, dataset->n_features);

  /* 1. Randomly select candidate features */
  int *features = random_select(dataset->n_features, k_features);
  if (!features) {
    return best;
  }

  double *col_vals = malloc((size_t)n * sizeof(double));
  int *left_idx = malloc((size_t)n * sizeof(int));
  int *right_idx = malloc((size_t)n * sizeof(int));
  if (!col_vals || !left_idx || !right_idx) {
    free(features);
    free(col_vals);
    free(left_idx);
    free(right_idx);
    return best;
  }

  // rfc_dataset_sample_indices *left_sub = malloc(sizeof(*left_sub));
  // rfc_dataset_sample_indices *right_sub = malloc(sizeof(*right_sub));

  for (int f = 0; f < k_features; ++f) {
    int feat = features[f];

    /* 2. Collect values and sort to build midpoint thresholds */
    for (int i = 0; i < n; ++i) {
      col_vals[i] = dataset->X[indices->indices[i]][feat];
    }
    qsort(col_vals, (size_t)n, sizeof(double), cmp_double);

    for (int i = 0; i < n - 1; ++i) {
      if (col_vals[i] == col_vals[i + 1]) {
        continue; /* duplicate value -> no split between them */
      }
      double threshold = 0.5 * (col_vals[i] + col_vals[i + 1]);

      /* 3. Partition samples into left and right subsets */
      int n_left = 0;
      int n_right = 0;
      for (int i_sample = 0; i_sample < n; ++i_sample) {
        int sample_id = indices->indices[i_sample];
        if (dataset->X[sample_id][feat] <= threshold) {
          left_idx[n_left++] = sample_id;
        } else {
          right_idx[n_right++] = sample_id;
        }
      }

      /* 4 & 5. Check min_samples_leaf; discard invalid candidates */
      if (n_left < (int)tree->min_samples_leaf ||
          n_right < (int)tree->min_samples_leaf) {
        continue;
      }

      /* 6. Calculate weighted Gini impurity */
      rfc_dataset_sample_indices left_sub = {.indices = left_idx,
                                             .count = n_left};
      rfc_dataset_sample_indices right_sub = {.indices = right_idx,
                                              .count = n_right};
      // {
      //   left_sub->indices = left_idx;
      //   left_sub->count = n_left;
      //
      //   right_sub->indices = right_idx;
      //   right_sub->count = n_right;
      // }

      double gini_left = calculate_gini(dataset, &left_sub);
      double gini_right = calculate_gini(dataset, &right_sub);
      // double gini_left = calculate_gini(dataset, left_sub);
      // double gini_right = calculate_gini(dataset, right_sub);
      double weighted_gini = ((double)n_left / (double)n) * gini_left +
                             ((double)n_right / (double)n) * gini_right;

      /* 7. Track best candidate */
      if (!best.is_valid || weighted_gini < best.gini) {
        best.feature_idx = feat;
        best.threshold = threshold;
        best.gini = weighted_gini;
        best.is_valid = true;
        free_sample_indices(best.left_indices);
        free_sample_indices(best.right_indices);
        best.left_indices = dup_sample_indices(left_idx, n_left);
        best.right_indices = dup_sample_indices(right_idx, n_right);
      }
    }
  }

  free(features);
  free(col_vals);
  free(left_idx);
  free(right_idx);
  return best;
}

static struct rfc_node *create_internal_node(rfc_split split) {

  struct rfc_node *node = malloc(sizeof(*node));

  if (!node)
    return NULL;

  {
    node->feature_idx = split.feature_idx;
    node->threshold = split.threshold;
    node->left = NULL;
    node->right = NULL;
    node->class_probabilities = NULL;
    node->is_leaf = false;
  }

  return node;
}

// static struct rfc_node *create_leaf(rfc_dataset *dataset,
//                                     rfc_dataset_sample_indices *indices) {
//
//   int n_classes = dataset->n_classes;
//
//   double *class_probabilities = malloc(sizeof(double) * n_classes);
//   if (!class_probabilities)
//     return NULL;
//
//   struct rfc_node *leaf = malloc(sizeof(*leaf));
//   if (!leaf)
//     return NULL;
//
//   rfc_target_class *target_class = rfc_get_target_class(dataset, indices);
//
//   for (int i = 0; i < n_classes; ++i) {
//
//     class_probabilities[i] = (double)target_class->count[i] / indices->count;
//   }
//
//   {
//     leaf->feature_idx = -1;
//     leaf->threshold = 0.0;
//     leaf->left = NULL;
//     leaf->right = NULL;
//     leaf->class_probabilities = class_probabilities;
//
//     leaf->is_leaf = true;
//   }
//   return leaf;
// }
static struct rfc_node *create_leaf(rfc_dataset *dataset,
                                    rfc_dataset_sample_indices *indices) {

  int n_classes = dataset->n_classes;

  if (n_classes <= 0 || indices->count <= 0)
    return NULL;

  rfc_target_class *target_class = rfc_get_target_class(dataset, indices);

  if (!target_class)
    return NULL;

  double *class_probabilities = calloc((size_t)n_classes, sizeof(double));

  if (!class_probabilities) {
    free(target_class->count);
    free(target_class);
    return NULL;
  }

  for (int i = 0; i < n_classes; ++i) {
    class_probabilities[i] = (double)target_class->count[i] / indices->count;
  }

  free(target_class->count);
  free(target_class);

  struct rfc_node *leaf = malloc(sizeof(*leaf));

  if (!leaf) {
    free(class_probabilities);
    return NULL;
  }

  leaf->feature_idx = -1;
  leaf->threshold = 0.0;
  leaf->left = NULL;
  leaf->right = NULL;
  leaf->class_probabilities = class_probabilities;
  leaf->is_leaf = true;

  return leaf;
}

// static struct rfc_node *build_tree_impl(rfc_tree *tree, rfc_dataset *dataset,
//                                         rfc_dataset_sample_indices *indices,
//                                         int depth) {
//
//   if (should_stop_splitting(tree, dataset, indices, depth)) {
//     return create_leaf(dataset, indices);
//   }
//
//   rfc_split split = rfc_split_find_best_split(tree, dataset, indices);
//
//   if (!split.is_valid)
//     return create_leaf(dataset, indices);
//
//   struct rfc_node *node = create_internal_node(split);
//
//   node->left = build_tree_impl(tree, dataset, split.left_indices, depth + 1);
//   node->right = build_tree_impl(tree, dataset, split.right_indices, depth +
//   1);
//
//   // free(split.left_indices);
//   // free(split.right_indices);
//   free_sample_indices(split.left_indices);
//   free_sample_indices(split.right_indices);
//
//   return node;
// }

static void free_node(struct rfc_node *node);

static struct rfc_node *build_tree_impl(rfc_tree *tree, rfc_dataset *dataset,
                                        rfc_dataset_sample_indices *indices,
                                        int depth) {
  // Validate input
  if (!tree || !dataset || !indices || indices->count <= 0) {
    return NULL;
  }

  // 1. Check stopping conditions
  if (should_stop_splitting(tree, dataset, indices, depth)) {
    return create_leaf(dataset, indices);
  }

  // 2. Find the best split
  rfc_split split = rfc_split_find_best_split(tree, dataset, indices);

  // 3. If no valid split exists, create a leaf
  if (!split.is_valid || !split.left_indices || !split.right_indices) {

    free_sample_indices(split.left_indices);
    free_sample_indices(split.right_indices);

    return create_leaf(dataset, indices);
  }

  // 4. Create an internal node
  struct rfc_node *node = create_internal_node(split);

  if (!node) {
    free_sample_indices(split.left_indices);
    free_sample_indices(split.right_indices);
    return NULL;
  }

  // 5. Recursively build left subtree
  node->left = build_tree_impl(tree, dataset, split.left_indices, depth + 1);

  // 6. Recursively build right subtree
  node->right = build_tree_impl(tree, dataset, split.right_indices, depth + 1);

  // 7. Free temporary sample indices
  free_sample_indices(split.left_indices);
  free_sample_indices(split.right_indices);

  // 8. Handle recursive allocation failures
  if (!node->left || !node->right) {
    free_node(node);
    return NULL;
  }

  return node;
}

// Recursively free a tree node and its children
static void free_node(struct rfc_node *node) {
  if (!node) {
    return;
  }

  free_node(node->left);
  free_node(node->right);

  free(node->class_probabilities);
  free(node);
}

void free_tree(rfc_tree *tree) {
  if (!tree) {
    return;
  }

  // Free the entire tree starting from root
  free_node(tree->root);

  // Free tree structure
  free(tree);
}

rfc_tree *build_tree(rfc_dataset *dataset, int max_depth, int min_samples_split,
                     int min_samples_leaf, int max_features) {

  rfc_tree *tree = malloc(sizeof(*tree));
  if (!tree)
    return NULL;

  rfc_dataset_sample_indices *indices = init_indices(dataset);
  if (!indices)
    return NULL;

  {
    tree->max_depth = max_depth;
    tree->min_samples_split = min_samples_split;
    tree->min_samples_leaf = min_samples_leaf;
    tree->max_features = max_features;
  }

  tree->root = build_tree_impl(tree, dataset, indices, 0);

  free_sample_indices(indices);

  if (!tree->root) {
    free(tree);
  }

  return tree;
}
