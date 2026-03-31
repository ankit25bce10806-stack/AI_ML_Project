# AI_ML_Project
Campus Placement Prediction Model

This project is a simple Machine Learning implementation designed to predict whether a student will be placed based on two key features: CGPA and Technical Score.
The project is developed as part of the Fundamentals of AI and ML course, specifically applying concepts from Module 3: Probability and Statistical Inference. It uses a Logistic Regression model to calculate the probability of placement and makes a classification decision based on a statistical threshold.

Core Concepts
This code serves as a practical application of the following Module 3 topics:
Data Representation: Organizing raw student data into structured formats using the Pandas library.
Mean and Variance: Manual calculation of the average and spread of CGPA to understand the data distribution.
Probability for ML: Utilizing the Sigmoid function within Logistic Regression to determine the likelihood of an outcome.
Statistical Decision Theory: Implementing a decision rule where a probability > 0.5 results in a "Placed" classification.

Prerequisites
Before running the code, ensure you have Python installed along with the following libraries:
pandas
numpy
scikit-learn

Code Logic
Data Creation: A synthetic dataset is created representing student profiles.
Statistical Analysis: The script calculates the Mean and Variance of the CGPA to provide a statistical summary of the input data.
Model Training: The data is split into training (80%) and testing (20%) sets. A Logistic Regression model is then trained on the training set.
Prediction: The model predicts outcomes for the test set and calculates the overall accuracy.
Probability Output: The script demonstrates how to predict the specific probability for a single new student profile.
