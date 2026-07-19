import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.datasets import make_blobs
from IPython.display import display


def dataset():

    X, _ = make_blobs(
        n_samples=2000,
        centers=4,
        cluster_std=0.8,
        random_state=2
    )

    data = pd.DataFrame(X, columns=['x1', 'x2'])

    print("Do you want to view first 10 data elements? (yes/no): ")

    if input().strip().lower() == 'yes':
        display(data.head(10))

    return data, X


def kmeans_model(data):

    mbk = MiniBatchKMeans(
        n_clusters=4,
        batch_size=40,
        random_state=1
    )

    labels = mbk.fit_predict(data)

    print("Learned cluster centroids for four clusters:")

    display(
        pd.DataFrame(
            mbk.cluster_centers_,
            columns=data.columns
        )
    )

    return mbk, labels


def cluster_new_data(mbk):

    testData = np.array([
        [1.2, 2.3],
        [-2.1, -1.5],
        [3.4, 4.2],
        [0.5, -2.2],
        [-3.1, 2.1]
    ])

    labels = mbk.predict(testData).reshape(-1, 1)

    df = pd.DataFrame(
        np.concatenate((testData, labels), axis=1),
        columns=['x1', 'x2', 'Assigned Cluster']
    )

    print("\nNew data cluster assignments:")
    display(df)


def view_cluster(labels, X, mbk):

    plt.scatter(X[:, 0], X[:, 1], c=labels)

    plt.scatter(
        mbk.cluster_centers_[:, 0],
        mbk.cluster_centers_[:, 1],
        s=200,
        marker='x'
    )

    plt.title("Mini-Batch K-Means Clustering")

    plt.show()


def main():

    data, X = dataset()

    mbk, labels = kmeans_model(data)

    print("Scatter plot of learned clusters:")

    view_cluster(labels, X, mbk)

    print("\nDo you want clustering for new data based on learned clusters? (yes/no): ")

    if input().strip().lower() == 'yes':

        cluster_new_data(mbk)


main()