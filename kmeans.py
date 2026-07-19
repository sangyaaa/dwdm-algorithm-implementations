import pandas as pd
import numpy as np
from IPython.display import display
from sklearn.cluster import KMeans


def dataset():

    ratings = [
        ['Aman', 5, 4, 1, 2],
        ['Riya', 4, 5, 2, 1],
        ['Sagar', 4, 4, 3, 2],
        ['Nita', 1, 2, 5, 4],
        ['Karan', 2, 1, 4, 5],
        ['Puja', 2, 2, 5, 4]
    ]

    cols = [
        'user',
        'Football',
        'Cricket',
        'Horror',
        'Romance'
    ]

    data = pd.DataFrame(ratings, columns=cols)

    print("Dataset:")
    display(data)

    return data


def kmeans_train(data):

    x = data.drop('user', axis=1)

    model = KMeans(n_clusters=2, random_state=1)

    model.fit(x)

    labels = model.labels_

    cluster_df = pd.DataFrame(
        labels,
        index=data.user,
        columns=['Cluster ID']
    )

    print("Cluster Assignment:")
    display(cluster_df)

    print("Cluster Centroids:")

    centroids = pd.DataFrame(
        model.cluster_centers_,
        columns=x.columns
    )

    display(centroids)

    return model


def new_users(model, data):

    test = np.array([
        [5, 4, 1, 1],
        [1, 2, 5, 5],
        [3, 3, 3, 2],
        [2, 1, 4, 5],
        [4, 5, 1, 2]
    ])

    users = np.array([
        'Rahul',
        'Sneha',
        'Bikram',
        'Anjali',
        'Roshan'
    ]).reshape(-1, 1)

    labels = model.predict(test).reshape(-1, 1)

    cols = data.columns.tolist()

    new_data = pd.DataFrame(
        np.concatenate((users, test), axis=1),
        columns=cols
    )

    print("New Users:")
    display(new_data)

    cols.append('Assigned Cluster')

    result = pd.DataFrame(
        np.concatenate((users, test, labels), axis=1),
        columns=cols
    )

    print("New Users with Assigned Cluster:")
    display(result)


def main():

    data = dataset()

    model = kmeans_train(data)

    new_users(model, data)


main()