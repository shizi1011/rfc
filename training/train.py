import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
import time

# Train a Random Forest model on the dataset that have csv format
def train(data_path, n_estimators=100, max_depth=4, random_state=42):
	"""
	Train a Random Forest model on the dataset that have csv format.

	Parameters:
	- data_path: str, path to the CSV file containing the dataset.
	- n_estimators: int, number of trees in the forest.
	- max_depth: int or None, maximum depth of the tree.
	- random_state: int, random seed for reproducibility.

	Returns:
	- clf: trained Random Forest model.
	"""
	# Load dataset from CSV
	data = pd.read_csv(data_path)
	X,y = data.iloc[:, :-1], data.iloc[:, -1]

	# Initialize and train the Random Forest model
	clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=-1)

	# Calculate time taken to fit the model
	begin = time.perf_counter()

	# Fit the model
	clf.fit(X, y)

	end = time.perf_counter()
	print(f"Time taken to fit the model: {end - begin:.4f} seconds for {n_estimators} trees with max_depth={max_depth}")

	return clf


	
