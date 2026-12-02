

import random
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


data=load_iris()

x=data.data
y=data.target



X_train, X_test, Y_train, Y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

model=DecisionTreeClassifier(random_state=42)


skf=StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for fold,(train_index,val_index) in enumerate(skf.split(X_train, Y_train),start=1):
  print("Fold:",fold)
  print("Training reccord:",len(train_index))
  print("Validation record:",len(val_index))
  print("Class Distribution:",np.bincount(Y_train[val_index]))
  print()

model=DecisionTreeClassifier(random_state=42)

param_grid={
    "max_depth":[1,2,3,5,10]
}

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=skf,
    scoring='accuracy'
)
grid_search.fit(X_train, Y_train)

print("Best parameters:",grid_search.best_params_)
print("Best cv accuracy:",grid_search.best_score_)


best_model=grid_search.best_estimator_

prediction=best_model.predict(X_test)

accuracy=accuracy_score(Y_test,prediction)

print("Accuracy:",accuracy)