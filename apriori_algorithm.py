import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
data = [
['Tea', 'Sugar', 'Biscuits'],
['Tea', 'Milk'],
['Milk', 'Sugar'],
['Tea', 'Milk', 'Sugar'],
['Biscuits', 'Milk']
]
te = TransactionEncoder()
df = pd.DataFrame(te.fit(data).transform(data), columns=te.columns_)
print("Encoded Data:\n")
print(df)
support = float(input("\nEnter minimum support value: "))
freq = apriori(df, min_support=support, use_colnames=True)
print("\nFrequent Itemsets:\n")
print(freq)
threshold = float(input("\nEnter threshold value: "))
rules = association_rules(freq, metric=metric, min_threshold=threshold)
print("\nAssociation Rules:\n")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])