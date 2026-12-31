import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def make_sample_dataset(n=200, seed=42):
    rng = np.random.default_rng(seed)
    locations = rng.choice(["Metro", "Suburb", "Town"], size=n)
    area = rng.integers(600, 3000, size=n)
    bedrooms = rng.integers(1, 5, size=n)
    age = rng.integers(0, 25, size=n)
    loc_bonus = np.where(locations == "Metro", 25, np.where(locations == "Suburb", 12, 0))
    price = (area * 0.045) + (bedrooms * 6.5) - (age * 0.6) + loc_bonus + rng.normal(0, 4, size=n)
    return pd.DataFrame({
        "area_sqft": area,
        "bedrooms": bedrooms,
        "age_years": age,
        "location": locations,
        "price_lakhs": np.round(price, 2)
    })


def main():
    df = make_sample_dataset()
    X = df.drop("price_lakhs", axis=1)
    y = df["price_lakhs"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["location"])], remainder="passthrough")

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    best_pipe, best_r2 = None, -1
    for name, model in models.items():
        pipe = Pipeline([("pre", pre), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        print(f"{name}: RMSE={rmse:.2f}, R2={r2:.3f}")
        if r2 > best_r2:
            best_r2, best_pipe = r2, pipe

    joblib.dump(best_pipe, "model.joblib")
    print("Saved best model to model.joblib")


if __name__ == "__main__":
    main()
