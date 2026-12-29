#include "rf.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

int main() {

  RandomForest rf;

  if (rf_load("rf_model.bin", &rf) != 0) {
    printf("Fail to load random forest classifier from file !\n");
    return EXIT_FAILURE;
  }
  int n_classes = rf.num_classes;

  //   float input[] = {5.1f, 3.5f, 1.4f, 0.2f};
  float input[] = {3.8079,    1.8995,  1465.3967, 106.5773, 319.5648, 110.8342,
                   3733.6205, 91.2798, 104.5449,  0.8894,   0.2946};

  double probabilities[n_classes];
  int prediction = rf_predict(&rf, input, probabilities);

  printf("Prediction: %d\n", prediction);

  for (int i = 0; i < n_classes; i++) {
    printf("Class %d: %.6f\n", i, probabilities[i]);
  }

  return 0;
}