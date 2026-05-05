import pandas as pd
import pickle 
from sklearn.linear_model import LinearRegression

df = pd.read_csv("data/student_score.csv")
X = df[["hours"]]
y = df["score"]

model = LinearRegression()

model.fit(X,y)

with open("models/model.pkl","wb") as f : 
    pickle.dump(model,f)
print("model trained succesfully")