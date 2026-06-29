import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="Crime Prediction & Monitoring System",
    layout="wide"
)

# ==========================
# LOAD DATA
# ==========================

@st.cache_data
def load_data():

    df = pd.read_csv("CrimesOnWomenData.csv")

    df['State'] = (
        df['State']
        .astype(str)
        .str.strip()
        .str.replace(r'\s+', ' ', regex=True)
        .str.title()
    )

    crime_columns = [
        'Rape',
        'K&A',
        'DD',
        'AoW',
        'AoM',
        'DV',
        'WT'
    ]

    df['Total_Crime'] = df[crime_columns].sum(axis=1)

    return df, crime_columns

df, crime_columns = load_data()

# ==========================
# MODEL TRAINING
# ==========================

states = sorted(df['State'].unique())

state_map = {
    state: idx
    for idx, state in enumerate(states)
}

df['State_Code'] = df['State'].map(state_map)

X = df[['State_Code', 'Year']]
y = df['Total_Crime']

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X, y)

# ==========================
# RISK LEVEL
# ==========================

avg_crime = df['Total_Crime'].mean()

def get_risk(total):

    if total >= avg_crime * 1.5:
        return "🔴 HIGH"

    elif total >= avg_crime:
        return "🟡 MEDIUM"

    else:
        return "🟢 LOW"

# ==========================
# RECOMMENDATION
# ==========================

def get_recommendation(crime):

    recommendations = {

        "Rape":
        "Increase women safety patrols and CCTV coverage.",

        "K&A":
        "Monitor transport hubs and vulnerable locations.",

        "DD":
        "Strengthen dowry awareness and legal enforcement.",

        "AoW":
        "Increase surveillance and emergency response teams.",

        "AoM":
        "Deploy women help desks and safety monitoring.",

        "DV":
        "Strengthen domestic violence support services.",

        "WT":
        "Increase anti-trafficking surveillance and checkpoints."
    }

    return recommendations.get(
        crime,
        "Maintain regular monitoring."
    )

# ==========================
# HEADER
# ==========================

st.title("🚔 Crime Prediction and Monitoring System")

st.markdown("""
### Data Science + Machine Learning + AI

- Crime Pattern Analysis
- Crime Forecasting
- Risk Assessment
- Security Recommendations
""")

# ==========================
# SIDEBAR
# ==========================

st.sidebar.header("Prediction Input")

selected_state = st.sidebar.selectbox(
    "Select State",
    states
)

selected_year = st.sidebar.slider(
    "Select Future Year",
    2024,
    2035,
    2027
)

# ==========================
# PREDICTION
# ==========================

state_code = state_map[selected_state]

predicted_total = model.predict(
    [[state_code, selected_year]]
)[0]

risk = get_risk(predicted_total)

state_data = df[
    df['State'] == selected_state
]

dominant_crime = (
    state_data[crime_columns]
    .sum()
    .idxmax()
)

# ==========================
# RESULT SECTION
# ==========================

st.subheader("Prediction Result")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Predicted Crimes",
        int(predicted_total)
    )

with col2:
    st.metric(
        "Risk Level",
        risk
    )

with col3:
    st.metric(
        "Dominant Crime",
        dominant_crime
    )

st.subheader("AI Recommendation")

st.success(
    get_recommendation(
        dominant_crime
    )
)

# ==========================
# TOP STATES CHART
# ==========================

st.subheader("Top 10 States")

state_crime = (
    df.groupby('State')['Total_Crime']
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

fig1, ax1 = plt.subplots(figsize=(8,4))

state_crime.plot(
    kind='bar',
    ax=ax1
)

ax1.set_title(
    "Top 10 States by Crime"
)

ax1.set_ylabel(
    "Total Crimes"
)

st.pyplot(fig1)

# ==========================
# YEARLY TREND
# ==========================

st.subheader("Yearly Crime Trend")

yearly = (
    df.groupby('Year')['Total_Crime']
    .sum()
)

fig2, ax2 = plt.subplots(figsize=(8,4))

yearly.plot(
    marker='o',
    ax=ax2
)

ax2.set_title(
    "Crime Trend Over Years"
)

ax2.set_ylabel(
    "Total Crimes"
)

st.pyplot(fig2)

# ==========================
# CRIME DISTRIBUTION
# ==========================

st.subheader("Crime Category Distribution")

crime_totals = df[
    crime_columns
].sum()

fig3, ax3 = plt.subplots(figsize=(8,4))

crime_totals.plot(
    kind='bar',
    ax=ax3
)

ax3.set_title(
    "Crime Category Distribution"
)

ax3.set_ylabel(
    "Cases"
)

st.pyplot(fig3)

# ==========================
# DATASET VIEW
# ==========================

st.subheader("Dataset Preview")

st.dataframe(
    df.head(20)
)