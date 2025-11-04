# train_and_pickle.py
# Run this in Colab or locally to train and save the model + transformer

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LassoCV
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings("ignore")

# -----------------------------
# 1. Load and clean data
# -----------------------------
df = pd.read_csv('Clean_Dataset.csv')
df = df.drop(["Unnamed: 0", "flight", "duration"], axis=1)
df = df.drop_duplicates()

# -----------------------------
# 2. Define features
# -----------------------------
ord_cols = ["class", "departure_time", "stops", "arrival_time"]
nominal_cols = ["airline", "source_city", "destination_city"]

order = {
    'class': ['Economy', 'Business'],
    'departure_time': ['Early_Morning','Morning','Afternoon','Evening','Night','Late_Night'],
    'stops': ['two_or_more', 'one', 'zero'],
    'arrival_time': ['Early_Morning','Morning','Afternoon','Evening','Night','Late_Night']
}

ordinal = OrdinalEncoder(categories=[order[col] for col in ord_cols])
onehot = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)

transformer = ColumnTransformer([
    ("ordinal", ordinal, ord_cols),
    ("nominal", onehot, nominal_cols)
], remainder="passthrough")

# -----------------------------
# 3. Split data
# -----------------------------
X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# -----------------------------
# 4. Fit transformer + train LassoCV
# -----------------------------
X_train_transformed = transformer.fit_transform(X_train)
X_test_transformed = transformer.transform(X_test)

lasso_cv = LassoCV(alphas=[0.001, 0.01, 0.1, 1, 10], cv=5, random_state=42, n_jobs=-1)
lasso_cv.fit(X_train_transformed, y_train)

best_alpha = lasso_cv.alpha_
print(f"Best alpha: {best_alpha}")

lasso_model = lasso_cv  # Already fitted

# Optional: evaluate
y_pred = lasso_model.predict(X_test_transformed)
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")

# -----------------------------
# 5. Save both artifacts
# -----------------------------
with open("encoding_model.pkl", "wb") as f:
    pickle.dump(transformer, f)

with open("model.pkl", "wb") as f:
    pickle.dump(lasso_model, f)

print("Pickles saved: encoding_model.pkl & model.pkl")