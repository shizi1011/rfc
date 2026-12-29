import numpy as np
import struct

MAGIC = b"RFCL"
VERSION = 1

def export_forest_to_bin(model, filename):
    n_trees = len(model.estimators_)
    n_features = model.n_features_in_
    n_classes = len(model.classes_)

    with open(filename, "wb") as f:

        # Header
        f.write(struct.pack(
            "<4sIIII",
            MAGIC,
            VERSION,
            n_trees,
            n_features,
            n_classes
        ))

        for estimator in model.estimators_:

            tree = estimator.tree_
            n_nodes = tree.node_count

            # Identify leaf nodes
            leaf_nodes = np.where(
                tree.children_left == -1
            )[0]

            n_leaves = len(leaf_nodes)

            # Tree header
            f.write(struct.pack("<II", n_nodes, n_leaves))

            # Map leaf node index to probability offset
            leaf_map = {
                node: i for i, node in enumerate(leaf_nodes)
            }

            # Node records
            for i in range(n_nodes):

                left = int(tree.children_left[i])
                right = int(tree.children_right[i])

                if left == -1:
                    feature = -1
                    prob_offset = leaf_map[i]
                    threshold = 0.0
                else:
                    feature = int(tree.feature[i])
                    prob_offset = -1
                    threshold = float(tree.threshold[i])

                f.write(struct.pack(
                    "<iiiid",
                    feature,
                    left,
                    right,
                    prob_offset,
                    threshold
                ))

            # Leaf probability distributions
            for node in leaf_nodes:

                probabilities = tree.value[node][0].astype(
                    np.float64
                )

                probabilities /= probabilities.sum()

                f.write(probabilities.astype("<f8").tobytes())

    print(f"Exported {n_trees} trees to {filename}")