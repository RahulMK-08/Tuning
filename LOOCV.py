from sklearn.datasets import load_iris
from sklearn.model_selection import LeaveOneOut
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier

data=load_iris()

x=data.data
y=data.target

print("Features:",x.shape)
print("Lables:",y.shape)

loo=LeaveOneOut()

for train_index,val_index in loo.split(x,y):
    print("Training records:",len(train_index))
    print("Validation record:",len(val_index))


    model=DecisionTreeClassifier(random_state=42)

    scores=cross_val_score(
        model,
        x,
        y,
        cv=loo,
        scoring='accuracy'
    )

    print("No of folds:",len(scores))
    print("Looc Accuracy:",scores.mean())