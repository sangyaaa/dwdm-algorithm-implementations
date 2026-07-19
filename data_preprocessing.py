import pandas as pd
import numpy as np
from IPython.display import display, HTML


def sampling(data):

    print("Displaying first five records:")
    display(data.head())

    print("\nRandom sample of 3 records:")
    display(data.sample(3, random_state=1))

    print("\nRandom 5% sample:")
    display(data.sample(frac=0.05, random_state=1))


def remove_missing(data):

    print('Rows before removing missing values =', data.shape[0])

    data = data.dropna()

    print('Rows after removing missing values =', data.shape[0])

    return data


def replace_missing(data):

    if 'age' not in data.columns:
        print("Column 'age' not found")
        return data

    print("Before replacing missing values:")
    print(data['age'][20:25])

    data['age'] = data['age'].fillna(data['age'].median())

    print("\nAfter replacing missing values:")
    print(data['age'][20:25])

    return data


def outlier(data):

    num = data.select_dtypes(include=np.number)

    Z = np.abs((num - num.mean()) / num.std())

    print('Rows before removing outliers =', data.shape[0])

    data_no_outlier = data[(Z < 3).all(axis=1)]

    print('Rows after removing outliers =', data_no_outlier.shape[0])

    return data_no_outlier


def duplicate(data):

    print('Duplicate rows =', data.duplicated().sum())

    print('Rows before removing duplicates =', data.shape[0])

    data = data.drop_duplicates()

    print('Rows after removing duplicates =', data.shape[0])

    return data


def discretization(data):

    if 'age' not in data.columns:
        print("Column 'age' not found")
        return

    age_data = data['age'].dropna()

    print("Age distribution:")
    print(age_data.value_counts().head())

    bins = pd.cut(age_data, bins=4)

    print("\nEqual width bins:")
    print(bins.value_counts())


def preprocess(data):

    print('Number of instances =', data.shape[0])
    print('Number of attributes =', data.shape[1])

    print("\nMissing values:")
    print(data.isna().sum())

    while True:

        print("""
To further preprocess select option:
0. Exit
1. Replace missing value by median
2. Remove missing value
3. Handle outlier
4. Remove duplicate
5. Sampling
6. Discretization
""")

        try:
            option = int(input("Enter option: "))

        except ValueError:
            print("Please enter a valid number.")
            continue

        if option == 0:
            print("Exiting preprocessing...")
            break

        elif option == 1:
            data = replace_missing(data)

        elif option == 2:
            data = remove_missing(data)

        elif option == 3:
            data = outlier(data)

        elif option == 4:
            data = duplicate(data)

        elif option == 5:
            sampling(data)

        elif option == 6:
            discretization(data)

        else:
            print("Enter correct choice")


def main():

    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"

    data = pd.read_csv(url)

    print("Do you want to view data? (yes/no)")
    choice = input().lower()

    if choice == 'yes':
        display(data.head())

    print("\nDo you want to remove noise and further preprocess data? (yes/no)")
    choice = input().lower()

    if choice == 'yes':
        preprocess(data)


main()