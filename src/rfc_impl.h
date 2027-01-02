#pragma once

typedef struct {
  int node_idx;
  int start;
  int end; // Exclusive
  int depth;
} rfc_stackitem;

typedef struct {
  rfc_stackitem *items;
  int size;
  int capacity;
} rfc_stack;

// Temporary sample used during split sorting
typedef struct {
  double value;
  int label;
  int sample_idx;
} rfc_split_simple;

// Best split information
typedef struct {
  int feature_idx;
  double threshold;
  double score;
  int valid;
} rfc_split_result;
