# Superstore Profitability Analysis

Third Year Computer Engineering mini project built with Python, Flask, Pandas, Matplotlib, Seaborn, Scikit-Learn, SQLite, HTML, CSS, JavaScript, and Bootstrap 5.

## Features

- Cleaned Superstore dataset with 2,500 rows and 12 useful columns
- Dataset overview cards with shape, missing values, duplicates, categories, products, and regions
- SQLite database table named sales_data
- Search, category filter, and region filter for records
- Profit, sales, discount, regional, product, and category analysis pages
- Nine automatically generated charts with four observations each
- Linear Regression model to predict Profit from Sales, Quantity, and Discount
- Fifteen business questions answered directly from the dataset
- Responsive dashboard UI with sidebar navigation, animated cards, hover effects, and gradient header

## How to Run

1. pip install -r requirements.txt
2. python app.py
3. Open the local Flask URL shown in the terminal, usually http://127.0.0.1:5000/

## Important Files

- app.py - Flask routes and web application
- analysis.py - data cleaning, chart generation, database creation, prediction model, and Q&A logic
- cleaned_superstore.csv - cleaned dataset used by the app
- database.db - SQLite database file, refreshed automatically when the app starts
- static/charts/ - chart images generated automatically when the app starts

## Dataset Note

The included file follows the Sample Superstore dataset schema and contains the required business columns: Order Date, Ship Date, Category, Sub-Category, Product Name, Sales, Quantity, Discount, Profit, Region, State, and Segment. The app recalculates all metrics, model results, observations, and business answers from the included CSV.
