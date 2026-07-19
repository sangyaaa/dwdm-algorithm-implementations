import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")

from IPython.display import display
from sklearn import cluster


def toy_dataset():

    ratings = [
        ['Aarav', 5, 4, 1, 2],
        ['Sneha', 4, 5, 2, 1],
        ['Rohan', 4, 3, 2, 2],
        ['Priya', 1, 2, 5, 4],
        ['Kabir', 2, 1, 4, 5],
        ['Anjali', 2, 2, 5, 4]
    ]

    titles = [
        'user',
        'Interstellar',
        'Inception',
        'Joker',
        'Avatar'
    ]

    movies = pd.DataFrame(ratings, columns=titles)

    print("Movie Ratings Dataset:")
    display(movies)

    return movies


def k_means_learn(k, movies):

    data = movies.drop('user', axis=1)

    k_means = cluster.KMeans(
        n_clusters=k,
        max_iter=50,
        random_state=1
    )

    k_means.fit(data)

    labels = k_means.labels_

    cluster_df = pd.DataFrame(
        labels,
        index=movies.user,
        columns=['Cluster ID']
    )

    print("\nCluster assignments:")
    display(cluster_df)

    print("\nLearned cluster centroids for two clusters 0 and 1:")

    centroids = k_means.cluster_centers_

    display(
        pd.DataFrame(
            centroids,
            columns=data.columns
        )
    )

    print("Now You can use cluster centroids to assign other users to clusters.")

    return k_means


def cluster_new_data(k_means, movies):

    testData = np.array([
        [5, 4, 1, 1],
        [2, 1, 5, 4],
        [3, 3, 2, 2],
        [1, 2, 4, 5],
        [4, 5, 1, 2]
    ])

    feature_names = movies.drop('user', axis=1).columns

    testData_df = pd.DataFrame(
        testData,
        columns=feature_names
    )

    labels = k_means.predict(testData_df).reshape(-1, 1)

    usernames = np.array([
        'Rahul',
        'Simran',
        'Amit',
        'Neha',
        'Dev'
    ]).reshape(-1, 1)

    cols = movies.columns.tolist()

    newusers = pd.DataFrame(
        np.concatenate((usernames, testData), axis=1),
        columns=cols
    )

    cols_with_cluster = cols + ['Assigned Cluster']

    newusers_cluster = pd.DataFrame(
        np.concatenate((usernames, testData, labels), axis=1),
        columns=cols_with_cluster
    )

    print("\nNew users (test data):")
    display(newusers)

    print("\nNew Users with their assigned cluster:")
    display(newusers_cluster)


def main():

    k = 2

    movies = toy_dataset()

    k_means = k_means_learn(k, movies)

    cluster_new_data(k_means, movies)


main()