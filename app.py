import base64
import io
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, 'cleaned_superstore.csv')
REQUIRED_COLUMNS = [
    'Order Date', 'Ship Date', 'Category', 'Sub-Category', 'Product Name',
    'Sales', 'Quantity', 'Discount', 'Profit', 'Region', 'State', 'Segment'
]
COLORS = ['#4361EE', '#3A0CA3', '#06D6A0', '#FFD166', '#EF476F', '#4CC9F0', '#7209B7']

app = Flask(__name__, template_folder='.')


def money(value):
    return '$' + format(float(value), ',.2f')


def load_data():
    df = pd.read_csv(CSV_FILE)
    df = df.drop_duplicates()
    df = df[REQUIRED_COLUMNS]
    df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], errors='coerce')
    for col in ['Sales', 'Quantity', 'Discount', 'Profit']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=REQUIRED_COLUMNS)
    if len(df) > 3000:
        df = df.head(3000)
    return df


def fig_to_base64():
    buffer = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buffer, format='png', dpi=135, bbox_inches='tight')
    plt.close()
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode('utf-8')


def chart_bar(title, series, horizontal=False, color='#4361EE'):
    plt.figure(figsize=(10, 5.8))
    if horizontal:
        colors = ['#EF476F' if v < 0 else color for v in series.values]
        plt.barh(series.index.astype(str), series.values, color=colors)
        plt.xlabel('Value')
    else:
        plt.bar(series.index.astype(str), series.values, color=COLORS[:len(series)])
        plt.ylabel('Value')
        plt.xticks(rotation=15, ha='right')
    plt.title(title, fontsize=16, fontweight='bold')
    plt.grid(axis='x' if horizontal else 'y', alpha=0.25)
    return fig_to_base64()


def chart_scatter(df):
    plt.figure(figsize=(10, 5.8))
    category_colors = {'Technology': '#4361EE', 'Furniture': '#EF476F', 'Office Supplies': '#06D6A0'}
    for category, group in df.groupby('Category'):
        plt.scatter(group['Discount'], group['Profit'], label=category, alpha=0.65, s=28, color=category_colors.get(category, '#3A0CA3'))
    plt.axhline(0, color='#172033', linewidth=1, alpha=0.45)
    plt.title('Discount vs Profit', fontsize=16, fontweight='bold')
    plt.xlabel('Discount')
    plt.ylabel('Profit')
    plt.legend()
    plt.grid(alpha=0.25)
    return fig_to_base64()


def chart_region(df):
    region_profit = df.groupby('Region')['Profit'].sum().sort_values(ascending=False)
    plt.figure(figsize=(9, 5.8))
    colors = ['#06D6A0' if v >= 0 else '#EF476F' for v in region_profit.values]
    plt.bar(region_profit.index.astype(str), region_profit.values, color=colors)
    plt.axhline(0, color='#172033', linewidth=1, alpha=0.55)
    plt.title('Region Wise Profit', fontsize=16, fontweight='bold')
    plt.ylabel('Profit')
    plt.grid(axis='y', alpha=0.25)
    return fig_to_base64()


def chart_line(df):
    monthly = df.set_index('Order Date').resample('ME')['Sales'].sum()
    plt.figure(figsize=(11, 5.8))
    plt.plot(monthly.index, monthly.values, color='#4361EE', linewidth=2.5, marker='o', markersize=4)
    plt.title('Monthly Sales Trend', fontsize=16, fontweight='bold')
    plt.xlabel('Month')
    plt.ylabel('Sales')
    plt.grid(alpha=0.25)
    return fig_to_base64()


def chart_heatmap(df):
    corr = df[['Sales', 'Quantity', 'Discount', 'Profit']].corr()
    plt.figure(figsize=(7.6, 5.8))
    plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(corr.columns)), corr.columns)
    plt.yticks(range(len(corr.columns)), corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            plt.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center', color='white' if abs(corr.iloc[i, j]) > 0.5 else '#172033', fontweight='bold')
    plt.title('Correlation Heatmap', fontsize=16, fontweight='bold')
    return fig_to_base64()


def chart_hist(df):
    plt.figure(figsize=(10, 5.8))
    plt.hist(df['Sales'], bins=35, color='#4361EE', edgecolor='white', alpha=0.9)
    plt.title('Sales Distribution', fontsize=16, fontweight='bold')
    plt.xlabel('Sales')
    plt.ylabel('Number of Orders')
    plt.grid(axis='y', alpha=0.25)
    return fig_to_base64()


def observations(df, key):
    sales_cat = df.groupby('Category')['Sales'].sum().sort_values(ascending=False)
    profit_cat = df.groupby('Category')['Profit'].sum().sort_values(ascending=False)
    region_profit = df.groupby('Region')['Profit'].sum().sort_values(ascending=False)
    discount_corr = df[['Discount', 'Profit']].corr().iloc[0, 1]
    loss_product = df.groupby('Product Name')['Profit'].sum().sort_values().index[0]
    return {
        'sales_category': [f'{sales_cat.index[0]} has the highest sales at {money(sales_cat.iloc[0])}.', f'{sales_cat.index[-1]} has the lowest category sales.', 'Sales are not equally distributed across all categories.', 'This helps decide which category needs stronger inventory planning.'],
        'profit_category': [f'{profit_cat.index[0]} gives the highest profit at {money(profit_cat.iloc[0])}.', f'{profit_cat.index[-1]} gives the lowest profit.', 'High sales do not always mean high profit.', 'Profit should be checked along with discount and product mix.'],
        'top_profit_products': ['The top products contribute strongly to total profitability.', 'These products should be promoted and kept in stock.', 'High-profit products can guide better pricing decisions.', 'Management can use this list for campaign planning.'],
        'loss_products': [f'{loss_product} creates the highest loss.', 'Loss products are commonly connected with high discount or low margin.', 'These products need pricing and discount review.', 'Reducing repeated losses can improve overall profit.'],
        'discount_profit': [f'Discount and profit correlation is {discount_corr:.2f}.', 'Higher discounts generally reduce profit in this dataset.', 'Discounts above 30% need stricter approval.', 'Discount strategy should focus on profit, not only sales.'],
        'region_profit': [f'{region_profit.index[0]} is the best region by profit.', f'{region_profit.index[-1]} is the weakest region by profit.', 'Regional performance varies because of product mix and discount behavior.', 'Weak regions need targeted business action.'],
        'monthly_sales': ['Monthly sales show clear ups and downs over time.', 'Peak months help plan campaigns and inventory.', 'Low months need stronger customer outreach.', 'Trend analysis helps monitor business growth.'],
        'heatmap': ['Sales, Quantity, Discount, and Profit are compared together.', 'Discount has an important relationship with Profit.', 'Correlation gives direction for deeper analysis.', 'The chart helps identify which numerical factors move together.'],
        'sales_distribution': ['Most orders are in the lower and medium sales range.', 'Few large orders create a long sales tail.', 'Large orders can strongly affect total revenue.', 'Distribution helps detect unusual sales patterns.']
    }[key]


def build_charts(df):
    top_profit = df.groupby('Product Name')['Profit'].sum().sort_values(ascending=False).head(10).sort_values()
    loss = df.groupby('Product Name')['Profit'].sum().sort_values().head(10).sort_values(ascending=False)
    return [
        {'id': 'sales', 'title': 'Sales by Category', 'image': chart_bar('Sales by Category', df.groupby('Category')['Sales'].sum().sort_values(ascending=False)), 'obs': observations(df, 'sales_category')},
        {'id': 'profit', 'title': 'Profit by Category', 'image': chart_bar('Profit by Category', df.groupby('Category')['Profit'].sum().sort_values(ascending=False)), 'obs': observations(df, 'profit_category')},
        {'id': 'product', 'title': 'Top 10 Profitable Products', 'image': chart_bar('Top 10 Profitable Products', top_profit, horizontal=True), 'obs': observations(df, 'top_profit_products')},
        {'id': 'product', 'title': 'Top 10 Loss Making Products', 'image': chart_bar('Top 10 Loss Making Products', loss, horizontal=True), 'obs': observations(df, 'loss_products')},
        {'id': 'discount', 'title': 'Discount vs Profit', 'image': chart_scatter(df), 'obs': observations(df, 'discount_profit')},
        {'id': 'region', 'title': 'Region Wise Profit', 'image': chart_region(df), 'obs': observations(df, 'region_profit')},
        {'id': 'sales', 'title': 'Monthly Sales Trend', 'image': chart_line(df), 'obs': observations(df, 'monthly_sales')},
        {'id': 'discount', 'title': 'Correlation Heatmap', 'image': chart_heatmap(df), 'obs': observations(df, 'heatmap')},
        {'id': 'sales', 'title': 'Sales Distribution', 'image': chart_hist(df), 'obs': observations(df, 'sales_distribution')},
    ]


def prediction(df):
    X = df[['Sales', 'Quantity', 'Discount']].values.astype(float)
    y = df['Profit'].values.astype(float)
    if SKLEARN_AVAILABLE:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = LinearRegression()
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        return {
            'MAE': round(float(mean_absolute_error(y_test, pred)), 2),
            'RMSE': round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
            'R2 Score': round(float(r2_score(y_test, pred)), 3),
            'Note': 'Linear Regression using Scikit-Learn'
        }
    X2 = np.column_stack([np.ones(len(X)), X])
    coef = np.linalg.lstsq(X2, y, rcond=None)[0]
    pred = X2.dot(coef)
    mae = np.mean(np.abs(y - pred))
    rmse = np.sqrt(np.mean((y - pred) ** 2))
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
    return {'MAE': round(float(mae), 2), 'RMSE': round(float(rmse), 2), 'R2 Score': round(float(r2), 3), 'Note': 'Linear Regression using NumPy fallback'}


def qa(df):
    cat_sales = df.groupby('Category')['Sales'].sum().sort_values(ascending=False)
    cat_profit = df.groupby('Category')['Profit'].sum().sort_values(ascending=False)
    prod_profit = df.groupby('Product Name')['Profit'].sum().sort_values(ascending=False)
    reg_sales = df.groupby('Region')['Sales'].sum().sort_values(ascending=False)
    reg_profit = df.groupby('Region')['Profit'].sum().sort_values(ascending=False)
    sub_profit = df.groupby('Sub-Category')['Profit'].sum().sort_values(ascending=False)
    month_sales = df.assign(Month=df['Order Date'].dt.strftime('%B %Y')).groupby('Month')['Sales'].sum().sort_values(ascending=False)
    loss_pct = df['Profit'].lt(0).mean() * 100
    corr = df[['Discount', 'Profit']].corr().iloc[0, 1]
    recs = f'1. Reduce high discounts for {sub_profit.index[-1]}. 2. Promote {cat_profit.index[0]} because it is most profitable. 3. Improve {reg_profit.index[-1]} using better pricing and product mix.'
    return [
        ('Which category generates the highest sales?', f'{cat_sales.index[0]} with {money(cat_sales.iloc[0])}.'),
        ('Which category generates the highest profit?', f'{cat_profit.index[0]} with {money(cat_profit.iloc[0])}.'),
        ('Which category generates the lowest profit?', f'{cat_profit.index[-1]} with {money(cat_profit.iloc[-1])}.'),
        ('Which product earns the highest profit?', f'{prod_profit.index[0]} with {money(prod_profit.iloc[0])}.'),
        ('Which product causes the highest loss?', f'{prod_profit.index[-1]} with {money(prod_profit.iloc[-1])}.'),
        ('Which region has the highest sales?', f'{reg_sales.index[0]} with {money(reg_sales.iloc[0])}.'),
        ('Which region has the highest profit?', f'{reg_profit.index[0]} with {money(reg_profit.iloc[0])}.'),
        ('Which region performs the worst?', f'{reg_profit.index[-1]} with {money(reg_profit.iloc[-1])} profit.'),
        ('How does discount affect profit?', f'The correlation is {corr:.2f}; higher discounts generally reduce profit.'),
        ('Which month has maximum sales?', f'{month_sales.index[0]} with {money(month_sales.iloc[0])}.'),
        ('Which month has minimum sales?', f'{month_sales.index[-1]} with {money(month_sales.iloc[-1])}.'),
        ('Which sub-category is most profitable?', f'{sub_profit.index[0]} with {money(sub_profit.iloc[0])}.'),
        ('Which sub-category is least profitable?', f'{sub_profit.index[-1]} with {money(sub_profit.iloc[-1])}.'),
        ('What percentage of products are loss-making?', f'{loss_pct:.2f}% of records are loss-making.'),
        ('What are the top three business recommendations?', recs),
    ]


def dataset_records(df):
    search = request.args.get('search', '').strip().lower()
    category = request.args.get('category', '').strip()
    region = request.args.get('region', '').strip()
    filtered = df.copy()
    if search:
        mask = filtered['Product Name'].str.lower().str.contains(search, na=False) | filtered['State'].str.lower().str.contains(search, na=False) | filtered['Segment'].str.lower().str.contains(search, na=False)
        filtered = filtered[mask]
    if category:
        filtered = filtered[filtered['Category'] == category]
    if region:
        filtered = filtered[filtered['Region'] == region]
    display = filtered.head(100).copy()
    display['Order Date'] = display['Order Date'].dt.strftime('%Y-%m-%d')
    display['Ship Date'] = display['Ship Date'].dt.strftime('%Y-%m-%d')
    return display.to_dict('records'), search, category, region


@app.route('/')
def home():
    df = load_data()
    records, search, selected_category, selected_region = dataset_records(df)
    info = {
        'Dataset Shape': f'{df.shape[0]} rows x {df.shape[1]} columns',
        'Number of Rows': df.shape[0],
        'Number of Columns': df.shape[1],
        'Missing Values': int(df.isna().sum().sum()),
        'Duplicate Records': int(pd.read_csv(CSV_FILE).duplicated().sum()),
        'Number of Categories': df['Category'].nunique(),
        'Number of Sub Categories': df['Sub-Category'].nunique(),
        'Number of Regions': df['Region'].nunique(),
        'Number of Products': df['Product Name'].nunique(),
    }
    totals = {
        'Sales': money(df['Sales'].sum()),
        'Profit': money(df['Profit'].sum()),
        'Orders': len(df),
        'Loss Orders': int((df['Profit'] < 0).sum())
    }
    return render_template('index.html', info=info, totals=totals, charts=build_charts(df), metrics=prediction(df), qa=qa(df), records=records, categories=sorted(df['Category'].unique()), regions=sorted(df['Region'].unique()), search=search, selected_category=selected_category, selected_region=selected_region)


if __name__ == '__main__':
    app.run(debug=True)
