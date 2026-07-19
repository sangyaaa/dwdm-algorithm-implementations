import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules
from IPython.display import display


def toy_dataset():

    data = [
        ['Bread', 'Milk', 'Butter'],
        ['Bread', 'Diapers', 'Beer', 'Eggs'],
        ['Milk', 'Diapers', 'Beer', 'Cola'],
        ['Bread', 'Milk', 'Diapers', 'Beer'],
        ['Bread', 'Milk', 'Diapers', 'Cola']
    ]

    print("Raw Data:")
    print(data)

    te = TransactionEncoder()

    df = pd.DataFrame(
        te.fit(data).transform(data),
        columns=te.columns_
    )

    print("\nEncoded Data:")
    display(df)

    return df


def frequent_itemset(data, support=0.5):

    frequent_itemsets = fpgrowth(
        data,
        min_support=support,
        use_colnames=True
    )

    print(f"\nFrequent Itemsets (min_support={support}):")
    display(frequent_itemsets)

    return frequent_itemsets


def association_rule(
    frequent_itemsets,
    metric="confidence",
    threshold=0.6
):

    if frequent_itemsets.empty:
        print("No frequent itemsets found.")
        return

    rules = association_rules(
        frequent_itemsets,
        metric=metric,
        min_threshold=threshold
    )

    print(f"\nAssociation Rules (metric={metric}, threshold={threshold}):")

    display(
        rules[
            [
                'antecedents',
                'consequents',
                'support',
                'confidence',
                'lift'
            ]
        ]
    )


def main():

    data = toy_dataset()

    frequent_itemsets = frequent_itemset(
        data,
        support=0.5
    )

    association_rule(
        frequent_itemsets,
        metric="confidence",
        threshold=0.6
    )


main()