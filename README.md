# Price Prediction Using Machine Learning

## 1. Project Overview

This project focuses on predicting prices using Machine Learning techniques based on available input features.

The model analyzes relevant features from the dataset and learns patterns to estimate the expected price.

The project uses Python and Scikit-learn to implement a simple Linear Regression model.

## 2. Problem Statement

The objective of this project is to develop a Machine Learning model that can predict prices based on different input parameters.

The model is trained using historical data and can generate price predictions for new records.

## 3. Technologies Used

- Python
- Pandas
- Scikit-learn
- Matplotlib
- Git
- GitHub

## 4. Machine Learning Algorithm

**Linear Regression**

Linear Regression is a supervised Machine Learning algorithm used to predict continuous numerical values.

The model learns the relationship between input features and the target price.

## 5. Features Used

The model uses the following input features:

- Pickup Latitude
- Pickup Longitude
- Delivery Latitude
- Delivery Longitude
- Market Index
- Quote Signal
- Weight

The target variable is the price.


## 6. Installation

Clone the repository:

```bash
git clone https://github.com/gautamprajapati009/price_prediction.git
```

Project directory:

```bash
cd freight_rate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 7. Running the Project

Run the Python file for training and testing :

```bash
python model.py
```

Run the Python file for prediction:

```bash
python prediction.py
```

Follow the project instructions to train the model and generate predictions.

## 8. Prediction

The trained Linear Regression model is used to predict prices for new input records.

The prediction process uses the relevant input features to estimate the price.

The project also supports generating predicted prices associated with Load IDs.

## 9. Evaluation

The model performance can be evaluated using:

- Mean Absolute Error (MAE)
- R-squared (R²)

These metrics help evaluate the accuracy and performance of the prediction model.

