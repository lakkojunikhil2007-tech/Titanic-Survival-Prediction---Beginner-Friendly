import pandas as pd 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score 
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.svm import SVC
import joblib

df= pd.read_csv("train.csv")
missing=df.isnull().sum().sort_values(ascending=False)
print(missing[missing>0])
df=df.drop(["Cabin","PassengerId","Name","Ticket"],axis=1)
for column in df.select_dtypes(include=['int64', 'float64']).columns:
    df[column] = df[column].fillna(df[column].mean())
for column in df.select_dtypes(include=['object','string']).columns:
    df[column] = df[column].fillna(df[column].mode()[0])
y=df["Survived"]
x=df.drop(["Survived"],axis=1)

X=pd.get_dummies(x)
print(X.shape)
print(X.columns)
X["FamilySize"] = X["SibSp"] + X["Parch"] + 1
X["IsAlone"] = (X["FamilySize"] == 1).astype(int)
X["AgeGroup"] = pd.cut(df["Age"], bins=[0,12,20,40,60,80], labels=False)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

model=LogisticRegression()
model.fit(X_train,y_train)
predictions=model.predict(X_test)

accuracy=accuracy_score(y_test,predictions)
print(accuracy)

model2=SVC(C=6,
           gamma="scale",
           kernel='rbf',
           probability=True
           )
model2.fit(X_train,y_train)
Predictions_svm=model2.predict(X_test)
probabilities=model2.predict_proba(X_test)
acc=accuracy_score(y_test,Predictions_svm)
print(acc)
print("Survival Probability:")
print(probabilities[:5])

cm=confusion_matrix(y_test,Predictions_svm)
print(cm)

knn=KNeighborsClassifier(n_neighbors=5) 
knn.fit(X_train,y_train)
predictions_k=knn.predict(X_test)
accuracy_knn=accuracy_score(y_test,predictions_k)
print(accuracy_knn)

print(classification_report(y_test,Predictions_svm))
joblib.dump(model2,"titanic_svm_model.pkl")
joblib.dump(scaler,"scaler.pkl")