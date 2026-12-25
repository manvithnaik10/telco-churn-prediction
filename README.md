# telco-churn-prediction
Predicting telecom customer churn with logistic regression, random forest and gradient boosting (scikit-learn)

## 1. Project Overview

The objective of this project is to predict whether a telecom customer is likely to leave the company (churn) using machine learning.

The project explores customer data, identifies patterns associated with churn, trains multiple classification models, and evaluates their performance.

## 2. Dataset

The project uses the Telco Customer Churn dataset.

Link: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

- Total records: 7,043
- Target variable: Churn
- Churned customers: approximately 26.5%
- Non-churned customers: approximately 73.5%

The customerID column was removed because it is an identifier and does not provide useful predictive information.

## 3. Tools and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab

## 4. Data Cleaning and Preprocessing

- Converted TotalCharges into a numeric column.
- Handled blank values in TotalCharges by replacing them with 0. These corresponded to customers with zero tenure.
- Converted the target variable Churn into numerical values (Yes = 1, No = 0).
- Used an 80:20 train-test split with stratification.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used a preprocessing pipeline to combine transformations with model training.

## 5. Exploratory Data Analysis

### Churn Drivers

The analysis shows that customers with month-to-month contracts are more likely to leave the company, with a churn rate of approximately 43%, compared to 11% for one-year contracts and 3% for two-year contracts. Customers who left had a much shorter average tenure of approximately 18 months, compared to 38 months for customers who stayed. Fiber internet customers also had a higher churn rate (41.9%) than DSL customers (19%). Additionally, customers who left generally had higher monthly charges, with a median of approximately $80 compared to $64 for customers who stayed.

However, fiber internet customers may also pay higher monthly charges, so service type and price could be related. These findings show associations with churn, not necessarily causal relationships.

## 6. Models and Evaluation

The following models were trained and evaluated:

- Logistic Regression
- Balanced Logistic Regression
- Random Forest
- Gradient Boosting

### Model Performance

| Model | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 65.7% | 55.9% | 60.4% | 84.2% |
| Balanced Logistic Regression | 50.4% | 78.3% | 61.4% | 84.1% |
| Random Forest | 61.0% | 47.6% | 53.5% | 82.4% |
| Gradient Boosting | 51.6% | 79.4% | 62.5% | 84.4% |

## 7. Summary

### 7.1 Handling Class Imbalance

Since only 26.5% of customers were leaving, the dataset was imbalanced. I used class balancing to give more importance to the minority class, i.e., customers who churned. I also used stratified train-test splitting to maintain approximately the same class distribution in both sets.

After balancing, recall increased from 55.9% to 78.3%, while precision decreased from 65.7% to 50.4%. ROC-AUC remained almost unchanged at approximately 0.84 (0.842 before and 0.841 after balancing). This suggests that class weighting changed the model's prediction behaviour, making it identify more churners, but did not meaningfully improve its ability to rank customers by churn risk.

The majority-class baseline accuracy was 73.5%, meaning that a model predicting every customer as a non-churner would still achieve 73.5% accuracy. Therefore, accuracy alone is not a reliable measure of performance for this imbalanced dataset. I focused more on recall, precision, F1-score and ROC-AUC.

### 7.2 Recall vs Precision

For a telecom company, I would prioritise recall. A missed churner is a lost customer and their future revenue, while a false alarm only costs a retention offer or a call. With class weighting, my logistic regression catches approximately 78% of churners, but only about half of the customers it flags actually leave. This trade-off is worthwhile only while the cost of an offer is less than the value of retaining a customer. Because the model outputs probabilities, the company can also tune the threshold to match its retention budget.

### 7.3 Model Selection

Balanced Logistic Regression achieved a precision of 50.4%, recall of 78.3%, F1-score of 61.4% and ROC-AUC of 84.1%. Gradient Boosting performed slightly better, with 51.6% precision, 79.4% recall, 62.5% F1-score and 84.4% ROC-AUC.

However, the performance difference is very small and may be due to sampling variation in the test set. Therefore, we cannot confidently conclude that Gradient Boosting is genuinely better.

I would prefer Balanced Logistic Regression because its performance is very close to Gradient Boosting while being simpler and easier to interpret. Its coefficients indicate which features increase or decrease the predicted likelihood of churn, helping the company understand the factors associated with customer churn and take appropriate action.

Random Forest was not selected because it had the lowest recall (47.6%) and ROC-AUC (82.4%) among the compared models, making it less suitable for our objective of identifying as many potential churners as possible.

## 8. How to Run

1. Open the notebook (`task2.ipynb`) in Google Colab.
2. Upload the Telco Customer Churn CSV dataset.
3. Update the dataset file path if necessary.
4. Run the notebook cells sequentially.

## 9. Conclusion

This project demonstrates a complete beginner-level machine learning workflow, from data cleaning and exploratory analysis to preprocessing, model training, and evaluation.

Balanced Logistic Regression was selected as the preferred model because it offers a good balance between performance, simplicity, and interpretability.
