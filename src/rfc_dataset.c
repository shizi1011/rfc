#include "rfc_dataset.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int rfc_dataset_count_columns(const char *line) {

  int cols = 1;
  for (const char *p = line; *p; ++p) {
    if (*p == ',')
      cols++;
  }
  return cols;
}

static void rfc_dataset_trim_newline(char *s) {

  size_t len = strlen(s);
  while (len > 0 && (s[len - 1] == '\n' || s[len - 1] == '\r')) {
    s[--len] = '\0';
  }
}

bool rfc_dataset_load(rfc_dataset *dataset, const char *path, int has_header) {

  if (!dataset || !path)
    return false;

  FILE *fp = fopen(path, "r");
  if (!fp) {
    perror("fopen");
    return false;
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
    return false;
  }

  int max_label = -1;
  int line_no = 0;

  while ((nread = getline(&line, &cap, fp)) != -1) {
    rfc_dataset_trim_newline(line);
    if (line[0] == '\0')
      continue; /* skip blank lines */

    if (has_header && line_no == 0) {
      line_no++;
      continue;
    }
    line_no++;

    int total_cols = rfc_dataset_count_columns(line);
    if (total_cols < 2) {
      fprintf(stderr,
              "Invalid CSV row %d: needs at least 1 feature and 1 label\n",
              line_no);
      free(line);
      fclose(fp);
      return false;
    }

    int n_feat = total_cols - 1;
    if (dataset->n_features == 0) {
      dataset->n_features = n_feat;
    } else if (n_feat != dataset->n_features) {
      fprintf(stderr, "Inconsistent column count at row %d\n", line_no);
      free(line);
      fclose(fp);
      return false;
    }

    if (dataset->n_samples == capacity) {
      capacity *= 2;
      double **new_X = realloc(dataset->X, (size_t)capacity * sizeof(double *));
      int *new_y = realloc(dataset->y, (size_t)capacity * sizeof(int));
      if (!new_X || !new_y) {
        free(line);
        fclose(fp);
        return false;
      }
      dataset->X = new_X;
      dataset->y = new_y;
    }

    double *row = malloc((size_t)dataset->n_features * sizeof(double));
    if (!row) {
      free(line);
      fclose(fp);
      return false;
    }

    char *cursor = line;
    for (int j = 0; j < dataset->n_features; ++j) {
      char *comma = strchr(cursor, ',');
      if (!comma) {
        free(row);
        free(line);
        fclose(fp);
        return false;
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
  return true;
}

void rfc_dataset_print_sample(const rfc_dataset *dataset, int max_rows) {

  int rows = dataset->n_samples < max_rows ? dataset->n_samples : max_rows;
  printf("Showing first %d of %d samples (%d features, %d classes):\n", rows,
         dataset->n_samples, dataset->n_features, dataset->n_classes);

  for (int i = 0; i < rows; ++i) {
    printf("  [%d] X = [", i);
    for (int j = 0; j < dataset->n_features; ++j) {
      if (j > 0)
        printf(", ");
      printf("%.4f", dataset->X[i][j]);
    }
    printf("] -> y = %d\n", dataset->y[i]);
  }
}

void rfc_dataset_free(rfc_dataset *dataset) {

  if (!dataset)
    return;

  for (int i = 0; i < dataset->n_samples; ++i) {
    free(dataset->X[i]);
  }

  free(dataset->X);
  free(dataset->y);
  memset(dataset, 0, sizeof(rfc_dataset));
}
