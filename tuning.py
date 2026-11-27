

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import RandomizedSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


data=load_iris()

x=data.data
y=data.target

X_train,X_test,Y_train,Y_test=train_test_split(
    x,y,test_size=0.2,random_state=42)


print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training labels:", Y_train.shape)
print("Testing labels:", Y_test.shape)

param_grid={
    'max_depth':[1, 2, 3, 5, 10, 15, 20, 25, 30, 40]
}

model=DecisionTreeClassifier(random_state=42)


grid_search=GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=5,
    scoring='accuracy'
)

grid_search.fit(X_train,Y_train)

# model.fit(X_train,Y_train)

# prediction=model.predict(X_test)

# accuracy=accuracy_score(Y_test,prediction)

# print("Accuracy:",accuracy)

# train_prediction=model.predict(X_train)
# test_prediction=model.predict(X_test)

# train_accuracy=accuracy_score(Y_train,train_prediction)
# test_accuracy=accuracy_score(Y_test,test_prediction)

# print("train_accuracy:",train_accuracy)
# print("test_accuracy:",test_accuracy)
print("Best paramtere:",grid_search.best_params_)
print("Best CV accuracy:",grid_search.best_score_)
# predictin=model.predict(X_test)

best_model=grid_search.best_estimator_

test_prediction=best_model.predict(X_test)

accuracy=accuracy_score(Y_test,test_prediction)

print("Test-accuracy:",accuracy)

train_prediction=best_model.predict(X_train)
train_accuracy=accuracy_score(Y_train,train_prediction)

print("Train accuracy:",train_accuracy)