import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings("ignore")

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("CrimesOnWomenData.csv")

print("\n===== DATASET PREVIEW =====")
print(df.head())

# ==========================
# CLEAN STATE NAMES
# ==========================

df['State'] = (
    df['State']
    .astype(str)
    .str.strip()
    .str.replace(r'\s+', ' ', regex=True)
    .str.title()
)

# Remove duplicates
df = df.drop_duplicates()

# ==========================
# TOTAL CRIME COLUMN
# ==========================

crime_columns = ['Rape', 'K&A', 'DD', 'AoW', 'AoM', 'DV', 'WT']

df['Total_Crime'] = df[crime_columns].sum(axis=1)

print("\nDataset Shape:", df.shape)

# ==========================
# DATA ANALYSIS
# ==========================

print("\n===== CRIME CATEGORY TOTALS =====")

for crime in crime_columns:
    print(f"{crime}: {df[crime].sum()}")

state_crime = df.groupby('State')['Total_Crime'].sum()

print("\n===== TOP 10 STATES =====")
print(state_crime.sort_values(ascending=False).head(10))

# ==========================
# MACHINE LEARNING
# ==========================

print("\n===== TRAINING MODEL =====")

all_states = sorted(df['State'].unique())

state_map = {
    state: idx
    for idx, state in enumerate(all_states)
}

df['State_Code'] = df['State'].map(state_map)

X = df[['State_Code', 'Year']]
y = df['Total_Crime']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

score = r2_score(y_test, predictions)

print(
    "\nModel Accuracy (R² Score):",
    round(score * 100, 2),
    "%"
)

# ==========================
# RISK ANALYSIS
# ==========================

overall_avg = df['Total_Crime'].mean()

def get_risk_level(total_crime):

    if total_crime >= overall_avg * 1.5:
        return "HIGH"

    elif total_crime >= overall_avg:
        return "MEDIUM"

    else:
        return "LOW"

# ==========================
# RECOMMENDATIONS
# ==========================

def get_recommendation(crime):

    recommendations = {

        'Rape':
        'Increase women safety patrols and CCTV coverage.',

        'K&A':
        'Monitor transport hubs and vulnerable locations.',

        'DD':
        'Strengthen dowry awareness and legal enforcement.',

        'AoW':
        'Increase surveillance and emergency response teams.',

        'AoM':
        'Deploy women help desks and safety monitoring.',

        'DV':
        'Strengthen domestic violence support services.',

        'WT':
        'Increase anti-trafficking surveillance and checkpoints.'
    }

    return recommendations.get(
        crime,
        'Maintain regular monitoring.'
    )

# ==========================
# AVAILABLE STATES
# ==========================

print("\n===== AVAILABLE STATES =====")

for state in all_states:
    print(state)

# ==========================
# PREDICTION MODULE
# ==========================

print("\n===== CRIME FORECASTING =====")

while True:

    state_name = input(
        "\nEnter State Name: "
    ).strip().title()

    if state_name not in state_map:

        print("State not found.")
        continue

    year = int(
        input("Enter Future Year: ")
    )

    state_code = state_map[state_name]

    predicted_total = model.predict(
        [[state_code, year]]
    )[0]

    risk = get_risk_level(
        predicted_total
    )

    state_data = df[
        df['State'] == state_name
    ]

    dominant_crime = (
        state_data[crime_columns]
        .sum()
        .idxmax()
    )

    print("\n==============================")
    print("CRIME PREDICTION RESULT")
    print("==============================")

    print("State:", state_name)
    print("Year:", year)

    print(
        "Predicted Total Crimes:",
        int(predicted_total)
    )

    print(
        "Risk Level:",
        risk
    )

    print(
        "Most Frequent Crime:",
        dominant_crime
    )

    print(
        "Recommendation:"
    )

    print(
        get_recommendation(
            dominant_crime
        )
    )

    choice = input(
        "\nPredict Again? (y/n): "
    )

    if choice.lower() != 'y':
        break

print("\nProgram Ended")