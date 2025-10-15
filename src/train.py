import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib
import os

# Load dataset
data_path = os.path.join(os.path.dirname(__file__), "../data/housing.csv")
df = pd.read_csv(data_path)

# Features and target
X = df[['Area', 'Bedrooms', 'Age']]
y = df['Price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
model_path = os.path.join(os.path.dirname(__file__), "../house_price_model.pkl")
joblib.dump(model, model_path)

print("✅ Model trained and saved as house_price_model.pkl")
