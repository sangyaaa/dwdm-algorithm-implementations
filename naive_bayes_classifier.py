import pandas as pd
from IPython.display import display_html
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate(y_test, y_pred):
    print("Confusion Matrix:")
    display_html(pd.DataFrame(confusion_matrix(y_test, y_pred)))

    print("Naive Bayes Accuracy :", accuracy_score(y_test, y_pred))

    print("Classification report:")
    report = pd.DataFrame(
        classification_report(y_test, y_pred, output_dict=True)
    ).transpose()

    display_html(report[['precision', 'recall', 'f1-score']].head(3))


def main():

    !wget -q https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv -O diabetes.csv

    cols = [
        'Pregnancies',
        'Glucose',
        'BloodPressure',
        'SkinThickness',
        'Insulin',
        'BMI',
        'DiabetesPedigreeFunction',
        'Age',
        'Outcome'
    ]

    data = pd.read_csv('diabetes.csv', names=cols)

    print("Columns in the dataset:", data.columns)

    print("Do you want to view top five data tuples of Dataset?")
    choice = input()

    if choice == 'yes':
        display_html(data.head())

    X = data.drop('Outcome', axis=1)
    Y = data['Outcome']

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.25,
        random_state=1
    )

    clf = GaussianNB().fit(X_train, Y_train)

    y_pred = clf.predict(X_test)

    predictions = pd.concat(
        [
            X_test.reset_index(drop=True),
            pd.Series(y_pred, name='Predicted Class')
        ],
        axis=1
    )

    print("Do you want to view the class label prediction for top five tuples of test data?")
    choice = input()

    if choice == 'yes':
        display_html(predictions.head())

    print("Do you want to view Evaluation result of model?")
    choice = input()

    if choice == 'yes':
        evaluate(Y_test, y_pred)


main()