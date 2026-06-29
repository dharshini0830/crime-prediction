# Crime Prediction and Monitoring System

## Overview

The Crime Prediction and Monitoring System is a Data Science, Machine Learning, and AI-based application designed to analyze crime patterns against women in India, predict future crime trends, and provide security recommendations.

The system uses historical crime data from various Indian states to forecast future crime rates and identify risk levels for different regions.

## Objectives

* Analyze crime patterns against women.
* Forecast future crime trends using Machine Learning.
* Identify high-risk states.
* Provide AI-based security recommendations.
* Visualize crime statistics using charts and graphs.

## Technologies Used

* Python
* Streamlit
* Pandas
* Matplotlib
* Scikit-Learn
* Machine Learning (Random Forest Regression)

## Dataset

Dataset Name: CrimesOnWomenData.csv

The dataset contains:

* State
* Year
* Rape Cases
* Kidnapping & Abduction (K&A)
* Dowry Deaths (DD)
* Assault on Women (AoW)
* Assault on Minors (AoM)
* Domestic Violence (DV)
* Women Trafficking (WT)

## Features

### Data Science Module

* Crime category analysis
* State-wise crime analysis
* Year-wise crime trend analysis
* Crime distribution visualization

### Machine Learning Module

* Crime forecasting using Random Forest Regression
* Future crime prediction based on state and year

### AI Module

* Risk level prediction

  * High Risk
  * Medium Risk
  * Low Risk
* Security recommendations based on dominant crime type

## Project Structure

Crime_Prediction_System/

├── app.py

├── CrimesOnWomenData.csv

└── README.md

## Installation

Install the required packages:

pip install -r requirements.txt

## Run the Application

streamlit run app.py

## Workflow

1. Load crime dataset.
2. Clean and preprocess data.
3. Calculate total crime cases.
4. Train Random Forest Regression model.
5. Predict future crime rates.
6. Determine risk level.
7. Generate AI-based recommendations.
8. Display results through Streamlit dashboard.

## Expected Output

* Predicted crime count for selected state and year.
* Risk level (Low / Medium / High).
* Most dominant crime type.
* Security recommendations.
* Crime analysis charts and visualizations.

## Future Enhancements

* District-level crime prediction.
* Real-time crime data integration.
* Crime hotspot mapping using GIS.
* Deep Learning based forecasting.
* Mobile application deployment.

## Conclusion

The Crime Prediction and Monitoring System demonstrates the integration of Data Science, Machine Learning, and Artificial Intelligence to support crime analysis and decision-making. The project helps authorities and researchers understand crime trends and implement preventive measures for public safety.
# crime-prediction
