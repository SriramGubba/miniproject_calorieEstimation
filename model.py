import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

#--------------------------------
# Load the dataset from the CSV file
df = pd.read_csv('strength_training_calorie_dataset_final.csv')
#--------------------------------
# --- Data Preparation ---

# Create an 'Effective_Weight' to handle bodyweight exercises
df['Effective_Weight'] = np.where(df['Weight_Lifted_kg'] == 0, df['Weight_kg'] * 0.65, df['Weight_Lifted_kg'])

# Engineer the 'Total_Volume' feature using the smarter Effective_Weight
df['Total_Volume'] = df['Sets'] * df['Reps'] * df['Effective_Weight']

# Define features (X) and target (y)
# We drop the target, leaky columns, and the intermediate 'Effective_Weight' column
X = df.drop(['Calories_Burned_T', 'Calories_Burned_PS', 'Calories_Burned_PR', 'Effective_Weight'], axis=1)
y = df['Calories_Burned_T']

# Convert categorical columns into a numerical format
X = pd.get_dummies(X)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#--------------------------------
# Create and train the Random Forest model
rf = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1  # Use all available CPU cores
)
rf.fit(X_train, y_train)
#--------------------------------
# ==============================================================================
# 4. PREDICTION FUNCTION (This is what your friend's app will use)
# ==============================================================================
def predict_calories(custom_input):
    """
    Predicts calorie burn based on a dictionary of workout details.

    This function takes a single workout input, prepares it by creating the
    'Effective_Weight' and 'Total_Volume' features, aligns its format to match
    the model's training data, and returns a single calorie prediction.
    """
    # Convert the input dictionary into a DataFrame
    input_df = pd.DataFrame([custom_input])

    # --- Feature Engineering for the new input ---
    # Create an 'Effective_Weight' to handle bodyweight exercises (e.g., Push-Ups)
    input_df['Effective_Weight'] = np.where(
        input_df['Weight_Lifted_kg'] == 0,
        input_df['Weight_kg'] * 0.65,
        input_df['Weight_Lifted_kg']
    )

    # Create the 'Total_Volume' feature using the smarter Effective_Weight
    input_df['Total_Volume'] = input_df['Sets'] * input_df['Reps'] * input_df['Effective_Weight']

    # One-hot encode categorical features and align columns to match the training data
    input_df_encoded = pd.get_dummies(input_df)
    final_input = input_df_encoded.reindex(columns=X_train.columns, fill_value=0)

    # Predict and return the result
    return round(rf.predict(final_input)[0], 2)


# ==============================================================================
# 5. EXAMPLE USAGE (This part only runs when you execute the script directly)
# ==============================================================================
if __name__ == '__main__':
    # This block is for testing the function to make sure it works.
    # Your friend can use this as a reference.
    
    # --- Example Workout ---
    example_workout = {
        'Age': 20,
        'Gender': 'Male',
        'Height_cm': 170,
        'Weight_kg': 80,
        'Body_Part': 'Legs',
        'Exercise': 'Squats',
        'Sets': 3,
        'Reps': 12,
        'Rest_sec': 90,
        'Weight_Lifted_kg': 50 # 50 kg
    }

    predicted_calories = predict_calories(example_workout)
    print(f"Predicted Calories for the example workout: {predicted_calories}")