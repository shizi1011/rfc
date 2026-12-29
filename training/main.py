from .train import train
from .export import export_forest_to_bin

def main():
	# Train the random forest model
	rf_model = train("data/engine_fault_detection_dataset.csv", n_estimators=500, max_depth=None, random_state=42)

	# Export the trained model to a binary file
	export_forest_to_bin(rf_model, "rf_model.bin")

if __name__ == "__main__":
	main()