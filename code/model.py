import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import numpy as np
import xgboost as xgb

# Load the new enhanced data
df = pd.read_csv('best_sales_data.csv')

# Define features (X) and target (y)
features = ['product_category', 'material', 'demand_index', 'material_cost',
            'artisan_experience_level', 'demand_to_cost_ratio', 'category_avg_price']
target = 'sale_price'

X = df[features]
y = df[target]

categorical_features = ['product_category', 'material']
numerical_features = ['demand_index', 'material_cost', 'artisan_experience_level',
                      'demand_to_cost_ratio', 'category_avg_price']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', 'passthrough', numerical_features)
    ])

# Create the model pipeline with XGBoost
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', xgb.XGBRegressor(random_state=42, n_jobs=-1))
])

# Best Hyperparameter Tuning Search Space for XGBoost
param_grid = {
    'regressor__n_estimators': [100, 200, 300, 400, 500],
    'regressor__learning_rate': [0.01, 0.05, 0.1, 0.2],
    'regressor__max_depth': [3, 4, 5, 6, 7, 8],
    'regressor__subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'regressor__colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'regressor__gamma': [0, 0.1, 0.2, 0.3],
}

random_search = RandomizedSearchCV(
    model_pipeline,
    param_distributions=param_grid,
    n_iter=100,
    cv=5,
    scoring='r2',
    random_state=42,
    n_jobs=-1
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

random_search.fit(X_train, y_train)

best_model = random_search.best_estimator_

score = best_model.score(X_test, y_test)
print(f"Best model's R-squared score on test data: {score:.4f}")
print(f"Best parameters found: {random_search.best_params_}")

joblib.dump(best_model, 'pricing_model_best.pkl')
print("Best model saved as pricing_model_best.pkl")