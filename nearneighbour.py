import pandas
import numpy
import sklearn

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

data = pandas.read_csv("iris.csv")

print(data)

x_data = data.drop(["species"], axis="columns")
y_data = data["species"].map({"setosa": 0, "versicolor": 1, "virginica": 2})

x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, test_size=0.2)

classifier = KNeighborsClassifier(n_neighbors=3)

classifier.fit(x_train, y_train)

y_preds = classifier.predict(x_test)

print(accuracy_score(y_test, y_preds))
print(classification_report(y_test, y_preds))