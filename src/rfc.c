#include "rfc.h"
#include "rfc_impl.h"

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void rfc_treenode_initialize(rfc_treenode *node) {

  node->feature_idx = -1;
  node->threshold = 0.0;

  node->left_child = -1;
  node->right_child = -1;

  node->class_label = 0;
  node->class_prob = NULL;
  node->is_leaf = 1;

  node->n_samples = 0;
  node->impurity = 0.0;
}

static void rfc_treenode_free(rfc_treenode *node) {

  free(node->class_prob);

  memset(node, 0, sizeof(rfc_treenode));
}

static bool rfc_tree_reserve(rfc_tree *tree, int required) {

  if (required <= tree->capacity)
    return true;

  int new_capacity = tree->capacity > 0 ? tree->capacity : 16;

  while (new_capacity < required) {
    if (new_capacity > INT_MAX / 2) {
      new_capacity = required;
      break;
    }
    new_capacity *= 2;
  }

  if ((size_t)new_capacity > SIZE_MAX / sizeof(rfc_treenode))
    return false;

  rfc_treenode *new_nodes =
      realloc(tree->nodes, new_capacity * sizeof(rfc_treenode));

  if (!new_nodes)
    return false;

  tree->nodes = new_nodes;
  tree->capacity = new_capacity;

  return true;
}

bool rfc_tree_init(rfc_tree *tree, int n_features, int n_classes, int max_depth,
                   int min_samples_split, int min_samples_leaf,
                   double min_impurity_decrease, int initial_capacity) {

  if (!tree || n_features <= 0 || n_classes <= 0 || max_depth < 0 ||
      min_samples_split < 2 || min_samples_leaf < 1 ||
      !isfinite(min_impurity_decrease) || min_impurity_decrease < 0.0)
    return false;

  memset(tree, 0, sizeof(rfc_tree));

  tree->n_features = n_features;
  tree->n_classes = n_classes;

  tree->max_depth = max_depth;
  tree->min_samples_split = min_samples_split;
  tree->min_samples_leaf = min_samples_leaf;

  tree->min_impurity_decrease = min_impurity_decrease;

  if (initial_capacity < 1)
    initial_capacity = 16;

  return rfc_tree_reserve(tree, initial_capacity);
}

static int rfc_tree_add_node(rfc_tree *tree) {

  if (tree->n_nodes == INT_MAX)
    return -1;

  if (!rfc_tree_reserve(tree, tree->n_nodes + 1))
    return -1;

  int idx = tree->n_nodes++;

  rfc_treenode_initialize(&tree->nodes[idx]);

  return idx;
}

static int rfc_stack_reserve(rfc_stack *stack, int required) {

  if (required <= stack->capacity)
    return 1;

  int new_capacity = stack->capacity > 0 ? stack->capacity : 16;

  while (new_capacity < required) {
    if (new_capacity > INT_MAX / 2) {
      new_capacity = required;
      break;
    }
    new_capacity *= 2;
  }

  if ((size_t)new_capacity > SIZE_MAX / sizeof(rfc_stackitem))
    return 0;

  rfc_stackitem *new_items =
      realloc(stack->items, new_capacity * sizeof(rfc_stackitem));

  if (!new_items)
    return 0;

  stack->items = new_items;
  stack->capacity = new_capacity;

  return 1;
}

static int rfc_stack_push(rfc_stack *stack, rfc_stackitem item) {

  if (stack->size == INT_MAX)
    return 0;

  if (!rfc_stack_reserve(stack, stack->size + 1))
    return 0;

  stack->items[stack->size++] = item;

  return 1;
}

static rfc_stackitem rfc_stack_pop(rfc_stack *stack) {
  return stack->items[--stack->size];
}

static double rfc_calculate_gini(const int *counts, int n_samples,
                                 int n_classes) {
  if (n_samples <= 0)
    return 0.0;

  double gini = 1.0;
  double inv_n = 1.0 / n_samples;

  for (int c = 0; c < n_classes; c++) {
    double p = counts[c] * inv_n;
    gini -= p * p;
  }

  return gini;
}

static int rfc_majority_class(const int *counts, int n_classes) {

  int best_class = 0;

  for (int c = 1; c < n_classes; c++) {
    if (counts[c] > counts[best_class])
      best_class = c;
  }

  return best_class;
}

static double *rfc_class_probabilities(const int *counts, int n_classes) {

  double *prob = malloc(n_classes * sizeof(double));

  if (!prob)
    return NULL;

  long total_counts = 0;

  for (int c = 0; c < n_classes; ++c) {
    total_counts += counts[c];
  }

  for (int c = 0; c < n_classes; ++c) {
    prob[c] = (double)counts[c] / total_counts;
  }

  return prob;
}

static int rfc_compare_samples(const void *a, const void *b) {

  const rfc_split_simple *sa = a;
  const rfc_split_simple *sb = b;

  if (sa->value < sb->value)
    return -1;

  if (sa->value > sb->value)
    return 1;

  if (sa->sample_idx < sb->sample_idx)
    return -1;

  if (sa->sample_idx > sb->sample_idx)
    return 1;

  return 0;
}

static double rfc_calculate_threshold(double a, double b) {

  double threshold = a * 0.5 + b * 0.5;

  if (threshold < a || threshold >= b)
    threshold = a;

  return threshold;
}

static rfc_split_result
rfc_find_best_split(const rfc_dataset *dataset, const int *sample_indices,
                    int start, int end, int min_samples_leaf,
                    const int *node_counts, int *left_counts, int *right_counts,
                    rfc_split_simple *sorted) {

  rfc_split_result best = {
      .feature_idx = -1, .threshold = 0.0, .score = INFINITY, .valid = 0};

  int n = end - start;
  int n_features = dataset->n_features;
  int n_classes = dataset->n_classes;

  for (int f = 0; f < n_features; f++) {

    // Build temporary feature samples

    for (int i = 0; i < n; i++) {
      int sample_idx = sample_indices[start + i];

      sorted[i].value = dataset->X[sample_idx][f];
      sorted[i].label = dataset->y[sample_idx];
      sorted[i].sample_idx = sample_idx;
    }

    // Sort by feature value

    qsort(sorted, (size_t)n, sizeof(rfc_split_simple), rfc_compare_samples);

    memset(left_counts, 0, (size_t)n_classes * sizeof(int));

    memcpy(right_counts, node_counts, (size_t)n_classes * sizeof(int));

    // Evaluate every valid boundary

    for (int i = 0; i < n - 1; i++) {

      int label = sorted[i].label;

      left_counts[label]++;
      right_counts[label]--;

      int n_left = i + 1;
      int n_right = n - n_left;

      // Both sides must have enough samples

      if (n_left < min_samples_leaf || n_right < min_samples_leaf)
        continue;

      double a = sorted[i].value;
      double b = sorted[i + 1].value;

      // No split between equal feature values

      if (a >= b)
        continue;

      double gini_left = rfc_calculate_gini(left_counts, n_left, n_classes);

      double gini_right = rfc_calculate_gini(right_counts, n_right, n_classes);

      double score =
          ((double)n_left / n) * gini_left + ((double)n_right / n) * gini_right;

      if (score < best.score) {

        best.feature_idx = f;

        best.threshold = rfc_calculate_threshold(a, b);

        best.score = score;
        best.valid = 1;
      }
    }
  }

  return best;
}

static int rfc_partition_samples(const rfc_dataset *dataset,
                                 int *sample_indices, int start, int end,
                                 int feature_idx, double threshold) {
  int left = start;
  int right = end - 1;

  int n_features = dataset->n_features;

  while (left <= right) {

    int idx = sample_indices[left];

    double value = dataset->X[idx][feature_idx];

    if (value <= threshold) {
      left++;
    } else {
      int temp = sample_indices[left];

      sample_indices[left] = sample_indices[right];
      sample_indices[right] = temp;

      right--;
    }
  }

  return left - start;
}

bool rfc_tree_fit(rfc_tree *tree, const rfc_dataset *dataset) {

  tree->n_nodes = 0;

  int n_samples = dataset->n_samples;
  int n_classes = dataset->n_classes;

  int *sample_indices = NULL;
  int *counts = NULL;
  int *left_counts = NULL;
  int *right_counts = NULL;

  rfc_split_simple *sorted = NULL;

  rfc_stack stack = {0};

  // Allocate shared workspace

  sample_indices = malloc(n_samples * sizeof(int));

  counts = calloc(n_classes, sizeof(int));

  left_counts = malloc(n_classes * sizeof(int));

  right_counts = malloc(n_classes * sizeof(int));

  sorted = malloc(n_samples * sizeof(rfc_split_simple));

  if (!sample_indices || !counts || !left_counts || !right_counts || !sorted)
    goto failure;

  // Initialize sample permutation

  for (int i = 0; i < n_samples; i++)
    sample_indices[i] = i;

  // Create root

  int root_idx = rfc_tree_add_node(tree);

  if (root_idx < 0)
    goto failure;

  rfc_stackitem root = {
      .node_idx = root_idx, .start = 0, .end = n_samples, .depth = 0};

  if (!rfc_stack_push(&stack, root))
    goto failure;

  // Iterative DFS

  while (stack.size > 0) {

    rfc_stackitem current = rfc_stack_pop(&stack);

    int node_idx = current.node_idx;

    int start = current.start;
    int end = current.end;
    int depth = current.depth;

    int n = end - start;

    // Calculate class distribution

    memset(counts, 0, (size_t)n_classes * sizeof(int));

    for (int i = start; i < end; i++) {

      int sample_idx = sample_indices[i];

      int label = dataset->y[sample_idx];

      counts[label]++;
    }

    double impurity = rfc_calculate_gini(counts, n, n_classes);

    int prediction = rfc_majority_class(counts, n_classes);

    // Initialize current node as a leaf

    rfc_treenode *node = &tree->nodes[node_idx];

    node->n_samples = n;
    node->impurity = impurity;
    node->class_label = prediction;
    node->class_prob = rfc_class_probabilities(counts, n_classes);
    node->is_leaf = 1;

    // Check stopping conditions

    if (depth >= tree->max_depth || n < tree->min_samples_split ||
        impurity <= 0.0)
      continue;

    // Find best split

    rfc_split_result split = rfc_find_best_split(
        dataset, sample_indices, start, end, tree->min_samples_leaf, counts,
        left_counts, right_counts, sorted);

    if (!split.valid)
      continue;

    // Check minimum impurity decrease

    double improvement = impurity - split.score;

    if (improvement <= tree->min_impurity_decrease)
      continue;

    // Partition samples in place

    int n_left = rfc_partition_samples(dataset, sample_indices, start, end,
                                       split.feature_idx, split.threshold);

    int n_right = n - n_left;

    if (n_left < tree->min_samples_leaf || n_right < tree->min_samples_leaf)
      continue;

    // Reserve memory before creating children

    if (tree->n_nodes > INT_MAX - 2)
      goto failure;

    if (!rfc_tree_reserve(tree, tree->n_nodes + 2))
      goto failure;

    if (stack.size > INT_MAX - 2)
      goto failure;

    if (!rfc_stack_reserve(&stack, stack.size + 2))
      goto failure;

    // Create children

    int left_idx = rfc_tree_add_node(tree);
    int right_idx = rfc_tree_add_node(tree);

    if (left_idx < 0 || right_idx < 0)
      goto failure;

    // Update current internal node

    node = &tree->nodes[node_idx];

    node->feature_idx = split.feature_idx;
    node->threshold = split.threshold;

    node->left_child = left_idx;
    node->right_child = right_idx;

    node->is_leaf = 0;

    // Push children onto DFS stack

    rfc_stackitem right_item = {.node_idx = right_idx,
                                .start = start + n_left,
                                .end = end,
                                .depth = depth + 1};

    rfc_stackitem left_item = {.node_idx = left_idx,
                               .start = start,
                               .end = start + n_left,
                               .depth = depth + 1};

    rfc_stack_push(&stack, right_item);
    rfc_stack_push(&stack, left_item);
  }

  free(sample_indices);
  free(counts);
  free(left_counts);
  free(right_counts);
  free(sorted);
  free(stack.items);

  return 1;

failure:

  free(sample_indices);
  free(counts);
  free(left_counts);
  free(right_counts);
  free(sorted);
  free(stack.items);

  tree->n_nodes = 0;

  return 0;
}

int rfc_tree_predict(const rfc_tree *tree, const double *x) {
  if (!tree || !tree->nodes || !x || tree->n_nodes <= 0)
    return -1;

  for (int f = 0; f < tree->n_features; f++) {
    if (!isfinite(x[f]))
      return -1;
  }

  int current_idx = 0;

  for (int steps = 0; steps < tree->n_nodes; steps++) {

    if (current_idx < 0 || current_idx >= tree->n_nodes)
      return -1;

    const rfc_treenode *node = &tree->nodes[current_idx];

    if (node->is_leaf)
      return node->class_label;

    if (node->feature_idx < 0 || node->feature_idx >= tree->n_features)
      return -1;

    if (node->left_child < 0 || node->left_child >= tree->n_nodes ||
        node->right_child < 0 || node->right_child >= tree->n_nodes)
      return -1;

    if (x[node->feature_idx] <= node->threshold)
      current_idx = node->left_child;
    else
      current_idx = node->right_child;
  }

  return -1;
}

double *rfc_tree_predict_proba(const rfc_tree *tree, const double *x) {
  if (!tree || !tree->nodes || !x || tree->n_nodes <= 0)
    return NULL;

  for (int f = 0; f < tree->n_features; f++) {
    if (!isfinite(x[f]))
      return NULL;
  }

  int current_idx = 0;

  for (int steps = 0; steps < tree->n_nodes; steps++) {

    if (current_idx < 0 || current_idx >= tree->n_nodes)
      return NULL;

    const rfc_treenode *node = &tree->nodes[current_idx];

    if (node->is_leaf)
      return node->class_prob;

    if (node->feature_idx < 0 || node->feature_idx >= tree->n_features)
      return NULL;

    if (node->left_child < 0 || node->left_child >= tree->n_nodes ||
        node->right_child < 0 || node->right_child >= tree->n_nodes)
      return NULL;

    if (x[node->feature_idx] <= node->threshold)
      current_idx = node->left_child;
    else
      current_idx = node->right_child;
  }

  return NULL;
}

void rfc_tree_print(const rfc_tree *tree) {
  if (!tree || !tree->nodes)
    return;

  printf("\nDecision Tree: %d nodes\n\n", tree->n_nodes);

  for (int i = 0; i < tree->n_nodes; i++) {

    const rfc_treenode *node = &tree->nodes[i];

    printf("Node %d | Samples: %d | Gini: %.4f", i, node->n_samples,
           node->impurity);

    if (node->is_leaf) {

      printf(" | LEAF | Class: %d\n", node->class_label);
    } else {

      printf(" | X[%d] <= %.6f", node->feature_idx, node->threshold);

      printf(" | Left: %d | Right: %d\n", node->left_child, node->right_child);
    }
  }
}

void rfc_tree_free(rfc_tree *tree) {

  if (!tree)
    return;

  for (int i = 0; i < tree->n_nodes; ++i) {
    rfc_treenode_free(&tree->nodes[i]);
  }

  free(tree->nodes);

  memset(tree, 0, sizeof(rfc_tree));
}
