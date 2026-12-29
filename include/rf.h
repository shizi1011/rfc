#include <stdint.h>

typedef struct {
  int32_t feature;
  int32_t left;
  int32_t right;
  int32_t prob_offset;
  double threshold;
} TreeNode;

typedef struct {
  int32_t num_nodes;
  int32_t num_leaves;

  TreeNode *nodes;
  double *leaf_probs;

} DecisionTree;

typedef struct {
  uint32_t num_trees;
  uint32_t num_features;
  uint32_t num_classes;

  DecisionTree *trees;

} RandomForest;

int rf_load(const char *filename, RandomForest *rf);
int rf_predict(const RandomForest *rf, const float *x, double *output_probs);
