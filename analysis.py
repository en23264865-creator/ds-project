import os
import sqlite3
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, 'cleaned_superstore.csv')
DB_PATH = os.path.join(BASE_DIR, 'database.db')
CHART_DIR = os.path.join(BASE_DIR, 'static', 'charts')
USEFUL_COLUMNS = ['Order Date', 'Ship Date', 'Category', 'Sub-Category', 'Product Name', 'Sales', 'Quantity', 'Discount', 'Profit', 'Region', 'State', 'Segment']
PALETTE = ['#4361EE', '#3A0CA3', '#06D6A0', '#FFD166', '#EF476F', '#4CC9F0', '#7209B7']

def load_data():
    df = pd.read_csv(DATASET_PATH).drop_duplicates()
    df = df[USEFUL_COLUMNS]
    df['Order Date'] = pd.to_datetime(df['Order Date'], errors='coerce')
    df['Ship Date'] = pd.to_datetime(df['Ship Date'], errors='coerce')
    for col in ['Sales', 'Quantity', 'Discount', 'Profit']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=USEFUL_COLUMNS).sort_values('Order Date').head(3000)
    df.to_csv(DATASET_PATH, index=False)
    return df

def dataset_info(df):
    raw = pd.read_csv(DATASET_PATH)
    return {'Dataset Shape': f'{df.shape[0]} rows x {df.shape[1]} columns', 'Number of Rows': int(df.shape[0]), 'Number of Columns': int(df.shape[1]), 'Missing Values': int(df.isna().sum().sum()), 'Duplicate Records': int(raw.duplicated().sum()), 'Number of Categories': int(df['Category'].nunique()), 'Number of Sub Categories': int(df['Sub-Category'].nunique()), 'Number of Regions': int(df['Region'].nunique()), 'Number of Products': int(df['Product Name'].nunique())}

def create_database(df):
    conn = sqlite3.connect(DB_PATH)
    db_df = df.copy()
    db_df['Order Date'] = db_df['Order Date'].dt.strftime('%Y-%m-%d')
    db_df['Ship Date'] = db_df['Ship Date'].dt.strftime('%Y-%m-%d')
    db_df.to_sql('sales_data', conn, if_exists='replace', index=False)
    conn.execute('CREATE INDEX IF NOT EXISTS idx_category ON sales_data(Category)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_region ON sales_data(Region)')
    conn.commit(); conn.close()

def money(value):
    return '$' + '{:,.2f}'.format(float(value))

def make_obs(title, df):
    sales_cat = df.groupby('Category')['Sales'].sum().sort_values(ascending=False)
    profit_cat = df.groupby('Category')['Profit'].sum().sort_values(ascending=False)
    loss_product = df.groupby('Product Name')['Profit'].sum().sort_values().index[0]
    top_region = df.groupby('Region')['Profit'].sum().sort_values(ascending=False).index[0]
    corr = df[['Sales', 'Quantity', 'Discount', 'Profit']].corr().loc['Discount', 'Profit']
    return {
        'sales_by_category': [f'{sales_cat.index[0]} contributes the highest sales with {money(sales_cat.iloc[0])}.', f'{sales_cat.index[-1]} records the lowest category sales in this cleaned sample.', 'Sales are concentrated in a few high-value categories, so inventory planning should follow category demand.', 'Managers can use this chart to compare revenue contribution before reviewing profit quality.'],
        'profit_by_category': [f'{profit_cat.index[0]} is the strongest profit category with {money(profit_cat.iloc[0])}.', f'{profit_cat.index[-1]} has the weakest profit result and needs margin review.', 'Profit does not always follow sales volume because discounts and product mix affect margins.', 'Category-level profit helps identify where growth is financially healthy.'],
        'top_profitable_products': ['The leading products create a large share of total profit.', 'High-profit products should receive priority in promotion and stock availability.', 'Premium technology and office products generally show better profit contribution.', 'These products can be used as reference points for pricing and bundling decisions.'],
        'loss_products': [f'{loss_product} is the biggest loss-making product in the cleaned dataset.', 'Loss-making products are often linked with high discounts or weak margins.', 'The business should review purchasing cost, discount policy, and demand for these products.', 'Removing or repricing repeated loss-makers can improve overall profitability.'],
        'discount_profit': [f'The discount-profit correlation is {corr:.2f}, showing the direction of discount impact.', 'Higher discounts frequently reduce profit, especially after the 30% discount level.', 'Some transactions remain profitable at low discounts, but aggressive discounts create risk.', 'Discount approval rules should consider expected margin, not only sales value.'],
        'region_profit': [f'{top_region} generates the highest regional profit.', 'Regional profit differences show that location and product mix influence performance.', 'Regions with weak profit should be checked for excess discounts and low-margin products.', 'Regional comparison supports targeted business strategy instead of one common policy.'],
        'monthly_sales': ['Monthly sales fluctuate across the order period, showing seasonality in demand.', 'Peak months can be used for campaign planning and inventory preparation.', 'Lower months need focused offers, customer outreach, or stock optimization.', 'Trend analysis helps management compare short-term growth with long-term direction.'],
        'heatmap': ['Sales and Quantity generally move together because larger orders increase revenue.', 'Discount has a visible relationship with Profit and should be monitored closely.', 'The heatmap summarizes relationships among the main numerical business variables.', 'Correlation does not prove causation, but it gives useful signals for deeper analysis.'],
        'sales_distribution': ['Most orders fall in lower and medium sales ranges.', 'A smaller number of large orders creates a long right-side tail in sales distribution.', 'Large orders are important because they can strongly influence total revenue.', 'Distribution analysis helps detect unusual transactions and pricing patterns.']
    }[title]

def save_bar(series, title, filename, xlabel='', ylabel='', horizontal=False):
    plt.figure(figsize=(10, 6)); colors = sns.color_palette(PALETTE, n_colors=len(series))
    if horizontal: ax = sns.barplot(x=series.values, y=series.index, palette=colors)
    else:
        ax = sns.barplot(x=series.index, y=series.values, palette=colors); plt.xticks(rotation=15, ha='right')
    ax.set_title(title, fontsize=16, weight='bold'); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.grid(axis='x' if horizontal else 'y', alpha=.25)
    plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, filename), dpi=140); plt.close()

def generate_charts(df):
    os.makedirs(CHART_DIR, exist_ok=True); chart_map = []
    sales_cat = df.groupby('Category')['Sales'].sum().sort_values(ascending=False); save_bar(sales_cat, 'Sales by Category', 'sales_by_category.png', ylabel='Sales'); chart_map.append(('Sales by Category', 'sales_by_category.png', make_obs('sales_by_category', df)))
    profit_cat = df.groupby('Category')['Profit'].sum().sort_values(ascending=False); save_bar(profit_cat, 'Profit by Category', 'profit_by_category.png', ylabel='Profit'); chart_map.append(('Profit by Category', 'profit_by_category.png', make_obs('profit_by_category', df)))
    top_profit = df.groupby('Product Name')['Profit'].sum().sort_values(ascending=False).head(10).sort_values(); save_bar(top_profit, 'Top 10 Profitable Products', 'top_profitable_products.png', xlabel='Profit', horizontal=True); chart_map.append(('Top 10 Profitable Products', 'top_profitable_products.png', make_obs('top_profitable_products', df)))
    loss = df.groupby('Product Name')['Profit'].sum().sort_values().head(10).sort_values(ascending=False); save_bar(loss, 'Top 10 Loss Making Products', 'loss_making_products.png', xlabel='Profit', horizontal=True); chart_map.append(('Top 10 Loss Making Products', 'loss_making_products.png', make_obs('loss_products', df)))
    plt.figure(figsize=(10, 6)); sns.scatterplot(data=df, x='Discount', y='Profit', hue='Category', palette=PALETTE[:3], alpha=.7); plt.title('Discount vs Profit', fontsize=16, weight='bold'); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, 'discount_vs_profit.png'), dpi=140); plt.close(); chart_map.append(('Discount vs Profit', 'discount_vs_profit.png', make_obs('discount_profit', df)))
    region_profit = df.groupby('Region')['Profit'].sum().sort_values(ascending=False); plt.figure(figsize=(8, 7)); plt.pie(region_profit.values, labels=region_profit.index, autopct='%1.1f%%', startangle=130, colors=PALETTE[:len(region_profit)], wedgeprops={'linewidth': 1, 'edgecolor': 'white'}); plt.title('Region Wise Profit', fontsize=16, weight='bold'); plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, 'region_profit.png'), dpi=140); plt.close(); chart_map.append(('Region Wise Profit', 'region_profit.png', make_obs('region_profit', df)))
    monthly = df.set_index('Order Date').resample('M')['Sales'].sum(); plt.figure(figsize=(11, 5.8)); sns.lineplot(x=monthly.index, y=monthly.values, color='#4361EE', linewidth=2.6, marker='o', markersize=4); plt.title('Monthly Sales Trend', fontsize=16, weight='bold'); plt.xlabel('Month'); plt.ylabel('Sales'); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, 'monthly_sales_trend.png'), dpi=140); plt.close(); chart_map.append(('Monthly Sales Trend', 'monthly_sales_trend.png', make_obs('monthly_sales', df)))
    plt.figure(figsize=(8, 6)); sns.heatmap(df[['Sales', 'Quantity', 'Discount', 'Profit']].corr(), annot=True, cmap='coolwarm', linewidths=.5, fmt='.2f'); plt.title('Correlation Heatmap', fontsize=16, weight='bold'); plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, 'correlation_heatmap.png'), dpi=140); plt.close(); chart_map.append(('Correlation Heatmap', 'correlation_heatmap.png', make_obs('heatmap', df)))
    plt.figure(figsize=(10, 6)); sns.histplot(df['Sales'], bins=35, kde=True, color='#4361EE'); plt.title('Sales Distribution', fontsize=16, weight='bold'); plt.xlabel('Sales'); plt.ylabel('Number of Orders'); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(os.path.join(CHART_DIR, 'sales_distribution.png'), dpi=140); plt.close(); chart_map.append(('Sales Distribution', 'sales_distribution.png', make_obs('sales_distribution', df)))
    return chart_map

def predictive_metrics(df):
    X = df[['Sales', 'Quantity', 'Discount']]; y = df['Profit']; X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    model = LinearRegression(); model.fit(X_train, y_train); pred = model.predict(X_test)
    return {'MAE': round(float(mean_absolute_error(y_test, pred)), 2), 'RMSE': round(float(np.sqrt(mean_squared_error(y_test, pred))), 2), 'R2 Score': round(float(r2_score(y_test, pred)), 3), 'Coefficients': dict(zip(X.columns, [round(float(v), 4) for v in model.coef_])), 'Intercept': round(float(model.intercept_), 2)}

def business_questions(df):
    cat_sales = df.groupby('Category')['Sales'].sum().sort_values(ascending=False); cat_profit = df.groupby('Category')['Profit'].sum().sort_values(ascending=False); prod_profit = df.groupby('Product Name')['Profit'].sum().sort_values(ascending=False); reg_sales = df.groupby('Region')['Sales'].sum().sort_values(ascending=False); reg_profit = df.groupby('Region')['Profit'].sum().sort_values(ascending=False); sub_profit = df.groupby('Sub-Category')['Profit'].sum().sort_values(ascending=False); month_sales = df.assign(Month=df['Order Date'].dt.strftime('%B %Y')).groupby('Month')['Sales'].sum().sort_values(ascending=False); loss_pct = (df['Profit'].lt(0).mean() * 100); corr = df[['Discount', 'Profit']].corr().iloc[0, 1]
    recs = [f'Reduce high discounts on weak-margin sub-categories such as {sub_profit.index[-1]} and review approval rules above 30%.', f'Prioritize stock and campaigns for {cat_profit.index[0]} because it produces the highest profit.', f'Improve {reg_profit.index[-1]} performance through regional pricing, product-mix review, and targeted sales support.']
    return [('Which category generates the highest sales?', f'{cat_sales.index[0]} generates the highest sales with {money(cat_sales.iloc[0])}.'), ('Which category generates the highest profit?', f'{cat_profit.index[0]} generates the highest profit with {money(cat_profit.iloc[0])}.'), ('Which category generates the lowest profit?', f'{cat_profit.index[-1]} generates the lowest profit with {money(cat_profit.iloc[-1])}.'), ('Which product earns the highest profit?', f'{prod_profit.index[0]} earns the highest profit with {money(prod_profit.iloc[0])}.'), ('Which product causes the highest loss?', f'{prod_profit.index[-1]} causes the highest loss with {money(prod_profit.iloc[-1])}.'), ('Which region has the highest sales?', f'{reg_sales.index[0]} has the highest sales with {money(reg_sales.iloc[0])}.'), ('Which region has the highest profit?', f'{reg_profit.index[0]} has the highest profit with {money(reg_profit.iloc[0])}.'), ('Which region performs the worst?', f'{reg_profit.index[-1]} performs the worst by profit with {money(reg_profit.iloc[-1])}.'), ('How does discount affect profit?', f'Discount and profit have a correlation of {corr:.2f}; higher discounts generally reduce profit in this dataset.'), ('Which month has maximum sales?', f'{month_sales.index[0]} has maximum sales with {money(month_sales.iloc[0])}.'), ('Which month has minimum sales?', f'{month_sales.index[-1]} has minimum sales with {money(month_sales.iloc[-1])}.'), ('Which sub-category is most profitable?', f'{sub_profit.index[0]} is the most profitable sub-category with {money(sub_profit.iloc[0])}.'), ('Which sub-category is least profitable?', f'{sub_profit.index[-1]} is the least profitable sub-category with {money(sub_profit.iloc[-1])}.'), ('What percentage of products are loss-making?', f'{loss_pct:.2f}% of order records are loss-making based on negative profit values.'), ('What are the top three business recommendations?', ' '.join([f'{i+1}. {r}' for i, r in enumerate(recs)]))]

def prepare_all():
    df = load_data(); create_database(df); charts = generate_charts(df)
    return {'df': df, 'info': dataset_info(df), 'charts': charts, 'metrics': predictive_metrics(df), 'qa': business_questions(df)}
