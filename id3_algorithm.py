import os
import pandas as pd
from IPython.display import display_html
from sklearn import tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def toy_dataset():
    data = {
        'Study': [1, 1, 0, 0, 1, 0],
        'Attendance': [1, 0, 1, 0, 1, 0],
        'Result': ['Pass', 'Pass', 'Fail', 'Fail', 'Pass', 'Fail']
    }
    df = pd.DataFrame(data)
    print("Do you want to view data?")
    if input().strip().lower() == 'yes':
        display_html(df)
    return df


def build_model(data):
    X = data.drop('Result', axis=1)
    Y = data['Result']
    clf = tree.DecisionTreeClassifier(criterion='entropy', max_depth=3)
    return clf.fit(X, Y)


def prediction_using_model(clf):
    testData = [
        [1, 1, 'Pass'],
        [1, 0, 'Pass'],
        [0, 1, 'Fail'],
        [0, 0, 'Fail']
    ]
    testData = pd.DataFrame(testData, columns=['Study', 'Attendance', 'Result'])
    print("Do you want to view test data?")
    if input().strip().lower() == 'yes':
        display_html(testData)

    y_test = testData['Result']
    x_test = testData.drop('Result', axis=1)
    y_pred = clf.predict(x_test)
    result = pd.DataFrame({'Predicted': y_pred})
    print("Prediction for your test data is:")
    display_html(result)
    print("Do you want to view Evaluation of model?")
    if input().strip().lower() == 'yes':
        model_evaluation(y_test, y_pred)


def model_evaluation(y_test, y_pred):
    print("Confusion Matrix:")
    cm = pd.DataFrame(confusion_matrix(y_test, y_pred))
    display_html(cm)
    print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred))
    report = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).transpose()
    display_html(report[['precision', 'recall', 'f1-score']])


def main():
    data = toy_dataset()
    model = build_model(data)
    tree.export_graphviz(
        model,
        out_file='tree.dot',
        feature_names=['Study', 'Attendance'],
        class_names=True
    )
    os.system('dot -Tpng tree.dot -o tree.png')
    print("Decision tree saved as tree.png")
    prediction_using_model(model)


if __name__ == '__main__':
    main()

