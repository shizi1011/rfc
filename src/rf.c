#include "rf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int rf_load(const char *filename, RandomForest *rf) {
  FILE *fp = fopen(filename, "rb");

  if (!fp) {
    printf("Cannot open file from reading !\n");
    return -1;
  }

  char magic[4];
  uint32_t version;

  // Load file metadata
  if (fread(magic, 1, 4, fp) != 4 || fread(&version, 4, 1, fp) != 1 ||
      fread(&rf->num_trees, 4, 1, fp) != 1 ||
      fread(&rf->num_features, 4, 1, fp) != 1 ||
      fread(&rf->num_classes, 4, 1, fp) != 1) {
    fclose(fp);
    return -1;
  }

  if (memcmp(magic, "RFCL", 4) != 0 || version != 1) {
    fclose(fp);
    return -1;
  }

  rf->trees = calloc(rf->num_trees, sizeof(DecisionTree));

  if (!rf->trees) {
    fclose(fp);
    return -1;
  }

  // Load random forest
  for (uint32_t t = 0; t < rf->num_trees; t++) {

    DecisionTree *tree = &rf->trees[t];

    fread(&tree->num_nodes, 4, 1, fp);
    fread(&tree->num_leaves, 4, 1, fp);

    tree->nodes = calloc(tree->num_nodes, sizeof(TreeNode));
    tree->leaf_probs =
        calloc((size_t)tree->num_leaves * rf->num_classes, sizeof(double));

    if (!tree->nodes || !tree->leaf_probs) {
      fclose(fp);
      return -1;
    }

    for (int i = 0; i < tree->num_nodes; i++) {
      TreeNode *node = &tree->nodes[i];

      fread(&node->feature, 4, 1, fp);
      fread(&node->left, 4, 1, fp);
      fread(&node->right, 4, 1, fp);
      fread(&node->prob_offset, 4, 1, fp);
      fread(&node->threshold, 8, 1, fp);
    }

    fread(tree->leaf_probs, sizeof(double),
          (size_t)tree->num_leaves * rf->num_classes, fp);
  }

  fclose(fp);
  return 0;
}

static void tree_predict(const DecisionTree *tree, const float *x,
                         int n_classes, double *probs) {
  int node_idx = 0;

  while (1) {
    const TreeNode *node = &tree->nodes[node_idx];

    // Leaf node
    if (node->feature == -1) {

      const double *leaf_prob =
          &tree->leaf_probs[(size_t)node->prob_offset * n_classes];

      for (int c = 0; c < n_classes; c++) {
        probs[c] = leaf_prob[c];
      }

      return;
    }

    // Decision node
    if (x[node->feature] <= node->threshold) {
      node_idx = node->left;
    } else {
      node_idx = node->right;
    }
  }
}

int rf_predict(const RandomForest *rf, const float *x, double *output_probs) {

  int n_classes = rf->num_classes;

  for (int c = 0; c < n_classes; c++) {
    output_probs[c] = 0.0;
  }

  double *tree_probs = calloc(n_classes, sizeof(double));

  if (!tree_probs)
    return -1;

  for (int t = 0; t < rf->num_trees; t++) {

    tree_predict(&rf->trees[t], x, n_classes, tree_probs);

    for (int c = 0; c < n_classes; c++) {
      output_probs[c] += tree_probs[c];
    }
  }

  // Average probabilities
  for (int c = 0; c < n_classes; c++) {
    output_probs[c] /= rf->num_trees;
  }

  free(tree_probs);

  // Argmax
  int predicted_class = 0;

  for (int c = 1; c < n_classes; c++) {
    if (output_probs[c] > output_probs[predicted_class]) {
      predicted_class = c;
    }
  }

  return predicted_class;
}