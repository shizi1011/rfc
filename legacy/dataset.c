#include "dataset.h"
#include <stdlib.h>

#include <stdio.h>
#include <string.h>

static int count_columns(const char *line) {
  int cols = 1;
  for (const char *p = line; *p; ++p) {
    if (*p == ',')
      cols++;
  }
  return cols;
}

static void trim_newline(char *s) {
  size_t len = strlen(s);
  while (len > 0 && (s[len - 1] == '\n' || s[len - 1] == '\r')) {
    s[--len] = '\0';
  }
}

int rfc_dataset_load(rfc_dataset *dataset, const char *path, int has_header) {
  if (!dataset || !path)
    return -1;

  FILE *fp = fopen(path, "r");
  if (!fp) {
    perror("fopen");
    return -1;
  }

  char *line = NULL;
  size_t cap = 0;
  ssize_t nread;

  int capacity = 64;
  dataset->n_samples = 0;
  dataset->n_features = 0;
  dataset->n_classes = 0;
  dataset->X = malloc((size_t)capacity * sizeof(double *));
  dataset->y = malloc((size_t)capacity * sizeof(int));
  if (!dataset->X || !dataset->y) {
    fclose(fp);
    return -1;
  }

  int max_label = -1;
  int line_no = 0;

  while ((nread = getline(&line, &cap, fp)) != -1) {
    trim_newline(line);
    if (line[0] == '\0')
      continue; /* skip blank lines */

    if (has_header && line_no == 0) {
      line_no++;
      continue;
    }
    line_no++;

    int total_cols = count_columns(line);
    if (total_cols < 2) {
      fprintf(stderr,
              "Invalid CSV row %d: needs at least 1 feature and 1 label\n",
              line_no);
      free(line);
      fclose(fp);
      return -1;
    }

    int n_feat = total_cols - 1;
    if (dataset->n_features == 0) {
      dataset->n_features = n_feat;
    } else if (n_feat != dataset->n_features) {
      fprintf(stderr, "Inconsistent column count at row %d\n", line_no);
      free(line);
      fclose(fp);
      return -1;
    }

    if (dataset->n_samples == capacity) {
      capacity *= 2;
      double **new_X = realloc(dataset->X, (size_t)capacity * sizeof(double *));
      int *new_y = realloc(dataset->y, (size_t)capacity * sizeof(int));
      if (!new_X || !new_y) {
        free(line);
        fclose(fp);
        return -1;
      }
      dataset->X = new_X;
      dataset->y = new_y;
    }

    double *row = malloc((size_t)dataset->n_features * sizeof(double));
    if (!row) {
      free(line);
      fclose(fp);
      return -1;
    }

    char *cursor = line;
    for (int j = 0; j < dataset->n_features; ++j) {
      char *comma = strchr(cursor, ',');
      if (!comma) {
        free(row);
        free(line);
        fclose(fp);
        return -1;
      }
      *comma = '\0';
      row[j] = strtod(cursor, NULL);
      cursor = comma + 1;
    }

    int label = (int)strtol(cursor, NULL, 10);
    if (label > max_label)
      max_label = label;

    dataset->X[dataset->n_samples] = row;
    dataset->y[dataset->n_samples] = label;
    dataset->n_samples++;
  }

  dataset->n_classes =
      (dataset->n_samples > 0 && max_label >= 0) ? (max_label + 1) : 0;

  free(line);
  fclose(fp);
  return 0;
}

void rfc_dataset_free(rfc_dataset *dataset) {
  if (!dataset)
    return;
  for (int i = 0; i < dataset->n_samples; ++i) {
    free(dataset->X[i]);
  }
  free(dataset->X);
  free(dataset->y);
  dataset->X = NULL;
  dataset->y = NULL;
  dataset->n_samples = 0;
  dataset->n_features = 0;
  dataset->n_classes = 0;
}
static void rfc_target_class_free(rfc_target_class *tc) {
  if (!tc)
    return;
  free(tc->count);
  free(tc);
}

rfc_target_class *
rfc_get_target_class(const rfc_dataset *dataset,
                     const rfc_dataset_sample_indices *indices) {
  if (!dataset || !indices || dataset->n_classes <= 0) {
    return NULL;
  }

  int n_classes = dataset->n_classes;

  rfc_target_class *res = malloc(sizeof(*res));
  if (!res)
    return NULL;

  res->count = calloc((size_t)n_classes, sizeof(*res->count));
  if (!res->count) {
    free(res);
    return NULL;
  }

  for (int i = 0; i < indices->count; ++i) {
    int sample_idx = indices->indices[i];
    if (sample_idx < 0 || sample_idx >= dataset->n_samples) {
      rfc_target_class_free(res);
      return NULL;
    }

    int label = dataset->y[sample_idx];
    if (label < 0 || label >= n_classes) {
      rfc_target_class_free(res);
      return NULL;
    }

    res->count[label] += 1;
  }

  return res;
}

double calculate_gini(const rfc_dataset *dataset,
                      const rfc_dataset_sample_indices *indices) {
  if (!dataset || !indices || indices->count <= 0) {
    return 0.0;
  }

  rfc_target_class *target_class = rfc_get_target_class(dataset, indices);
  if (!target_class) {
    return 0.0;
  }

  double total = (double)indices->count;
  double sum_sq = 0.0;

  for (int c = 0; c < dataset->n_classes; ++c) {
    double p = (double)target_class->count[c] / total;
    sum_sq += p * p;
  }

  rfc_target_class_free(target_class);
  return 1.0 - sum_sq;
}
