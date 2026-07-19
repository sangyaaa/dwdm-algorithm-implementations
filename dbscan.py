import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler


data = {
    "x": [5, 6, 7, 8, 9, 50, 52, 54, 55, 57, 100, 102, 104, 106, 108, 170, 15, 90],
    "y": [10, 12, 11, 14, 13, 60, 62, 58, 65, 61, 20, 22, 19, 24, 21, 150, 140, 80]
}

df = pd.DataFrame(data)


choice1 = input("Do you want to view data? (yes/no): ")

if choice1.lower() == "yes":
    print("\nFirst five data points:\n")
    print(df.head())


choice2 = input(
    "\nDo you want to view scatter plot of data? (yes/no): "
)

if choice2.lower() == "yes":
    plt.figure(figsize=(6, 5))
    plt.scatter(df["x"], df["y"])
    plt.title("Data points scatter plot")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.show()


X = df.values
X = StandardScaler().fit_transform(X)

model = DBSCAN(eps=0.5, min_samples=3)

clusters = model.fit_predict(X)

print("\nClusters constructed by DBSCAN:")

print(clusters)

print("\nGenerating final Cluster Plot...")

plt.figure(figsize=(7, 6))

scatter = plt.scatter(
    df["x"],
    df["y"],
    c=clusters,
    cmap="rainbow",
    s=80
)

plt.xlabel("x")
plt.ylabel("y")

cbar = plt.colorbar(scatter)
cbar.set_label("Cluster ID")

plt.show()

print("\nCONCLUSION")
print("DBSCAN successfully identified clusters and detected noise points.")