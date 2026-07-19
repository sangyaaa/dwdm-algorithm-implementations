import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn_extra.cluster import KMedoids
from sklearn.datasets import make_blobs
from IPython.display import display


def dataset():

    X, _ = make_blobs(
        n_samples=600,
        centers=4,
        cluster_std=0.5,
        random_state=2
    )

    data = pd.DataFrame(X, columns=['x1', 'x2'])

    choice = input(
        "Do you want to view first 10 data elements? (yes/no): "
    ).strip().lower()

    if choice == "yes":
        display(data.head(10))

    return data, X


def run_kmedoids(data):

    model = KMedoids(
        n_clusters=4,
        random_state=1
    )

    model.fit(data)

    print("\nLearned medoid centers:")

    display(
        pd.DataFrame(
            model.cluster_centers_,
            columns=data.columns
        )
    )

    return model, model.labels_


def cluster_new_data(model):

    test_data = np.array([
        [1.2, 2.3],
        [-2.1, -1.4],
        [3.4, 4.5],
        [0.4, -2.0],
        [-3.0, 2.1]
    ])

    labels = model.predict(test_data)

    df = pd.DataFrame(
        test_data,
        columns=["x1", "x2"]
    )

    df["Cluster"] = labels

    print("\nNew data cluster assignments:")
    display(df)


def view_cluster(labels, X, model):

    plt.scatter(X[:, 0], X[:, 1], c=labels)

    plt.scatter(
        model.cluster_centers_[:, 0],
        model.cluster_centers_[:, 1],
        c='red',
        s=150,
        marker='D'
    )

    plt.title("K-Medoids Clustering Result")

    plt.show()


def main():

    data, X = dataset()

    model, labels = run_kmedoids(data)

    choice = input(
        "\nView scatter plot? (yes/no): "
    ).strip().lower()

    if choice == "yes":
        view_cluster(labels, X, model)

    choice = input(
        "\nCluster new data? (yes/no): "
    ).strip().lower()

    if choice == "yes":
        cluster_new_data(model)


main()