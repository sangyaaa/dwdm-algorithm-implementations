import pandas as pd
from IPython.display import display_html
from scipy.cluster import hierarchy
import matplotlib.pyplot as plt

def toy_dataset():

    items = [
        ['Rose', 1, 0, 0, 1, 'Flower'],
        ['Lily', 1, 0, 0, 1, 'Flower'],
        ['Tulip', 1, 0, 0, 1, 'Flower'],
        ['Sunflower', 1, 0, 0, 1, 'Flower'],
        ['Mango', 1, 1, 0, 0, 'Fruit'],
        ['Apple', 1, 1, 0, 0, 'Fruit'],
        ['Banana', 1, 1, 0, 0, 'Fruit'],
        ['Grapes', 1, 1, 0, 0, 'Fruit'],
        ['Carrot', 0, 1, 1, 0, 'Vegetable'],
        ['Potato', 0, 1, 1, 0, 'Vegetable'],
        ['Onion', 0, 1, 1, 0, 'Vegetable'],
        ['Radish', 0, 1, 1, 0, 'Vegetable'],
        ['Cactus', 1, 0, 0, 0, 'Plant'],
        ['Bamboo', 1, 0, 0, 0, 'Plant'],
        ['Aloe', 1, 0, 0, 0, 'Plant']
    ]

    cols = [
        'Name',
        'Colorful',
        'Sweet',
        'Underground',
        'Has_petals',
        'Class'
    ]

    data = pd.DataFrame(items, columns=cols)

    print("Do you want to view data:")
    choice = input()

    if choice == 'yes':
        display_html(data)

    return data


def cluster_show(names, X, method):

    Z = hierarchy.linkage(
        X.to_numpy(),
        method
    )

    hierarchy.dendrogram(
        Z,
        labels=names.tolist(),
        orientation='right'
    )

    plt.show()


def main():

    data = toy_dataset()

    names = data['Name']

    X = data.drop(['Name', 'Class'], axis=1)

    print("Your data is ready!")

    print("""
Select your option:
1. Single_Link
2. Complete_Link
3. Group_average
4. Centroid
5. Ward
""")

    choice = int(input())

    if choice == 1:
        cluster_show(names, X, 'single')

    elif choice == 2:
        cluster_show(names, X, 'complete')

    elif choice == 3:
        cluster_show(names, X, 'average')

    elif choice == 4:
        cluster_show(names, X, 'centroid')

    elif choice == 5:
        cluster_show(names, X, 'ward')

    else:
        print("Enter correct choice next time")


main()