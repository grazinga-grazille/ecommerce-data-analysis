# E-Commerce Sales Analysis

Exploratory data analysis of Brazilian e-commerce sales data, structured around
four business questions: revenue trends, product performance, geographic
distribution, and customer experience.

## Project Structure

```
ecommerce-data-analysis/
├── dashboard.py              # Streamlit interactive dashboard
├── EDA_Refactored.ipynb      # Main analysis notebook
├── data_loader.py            # Data loading, cleaning, and preparation functions
├── business_metrics.py       # Business metric calculation functions
├── requirements.txt          # Python dependencies
└── ecommerce_data/           # Raw CSV datasets
    ├── orders_dataset.csv
    ├── order_items_dataset.csv
    ├── products_dataset.csv
    ├── customers_dataset.csv
    ├── order_reviews_dataset.csv
    └── order_payments_dataset.csv
```

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Streamlit Dashboard

The interactive dashboard (`dashboard.py`) surfaces all four analysis areas in
a single page with globally-applied filters.

### Running the dashboard

```bash
streamlit run dashboard.py
```

### Layout

| Section | Content |
|---------|---------|
| **Header** | Title (left) + Year / Month filters (right) |
| **KPI Row** | Total Revenue · Monthly Growth · Avg Order Value · Total Orders |
| **Charts – row 1** | Revenue trend (current vs prior year) · Top 10 categories by revenue |
| **Charts – row 2** | Revenue by state (choropleth) · Avg review score by delivery bucket |
| **Bottom Row** | Avg delivery time · Average review score with stars |

Changing either filter immediately re-computes all KPIs and redraws every
chart. Trend indicators compare the selected period against the same period
one year prior — green for improvement, red for decline (delivery time is
inverted: a shorter time is shown in green).

## Running the Analysis (Notebook)

Open and run `EDA_Refactored.ipynb` in Jupyter:

```bash
jupyter notebook EDA_Refactored.ipynb
```

### Changing the Analysis Period

The notebook is configurable via three variables in the **Configuration** cell
(Section 1):

```python
ANALYSIS_YEAR   = 2023   # Year to analyse
ANALYSIS_MONTH  = None   # Month (1-12), or None for the full year
COMPARISON_YEAR = 2022   # Year used for year-over-year comparisons
```

Examples:

| Goal | Settings |
|------|----------|
| Full year 2023 vs 2022 | `ANALYSIS_YEAR=2023`, `ANALYSIS_MONTH=None` |
| March 2023 vs March 2022 | `ANALYSIS_YEAR=2023`, `ANALYSIS_MONTH=3` |
| Full year 2022 vs 2021 | `ANALYSIS_YEAR=2022`, `ANALYSIS_MONTH=None` |

Re-run all cells after changing these values.

## Module Reference

### data_loader.py

Handles all I/O and data preparation. Key functions:

| Function | Description |
|----------|-------------|
| `load_raw_data(data_dir)` | Load all six CSVs into a dictionary of DataFrames |
| `parse_datetime_columns(orders)` | Parse timestamp strings to datetime objects |
| `build_sales_data(orders, order_items)` | Merge items with orders into one sales table |
| `filter_delivered_orders(sales_data)` | Keep only delivered orders |
| `add_temporal_features(df)` | Add integer `year` and `month` columns |
| `filter_by_period(df, year, month)` | Slice to a specific year/month |
| `build_sales_with_categories(sales_df, products)` | Enrich with product category names |
| `build_sales_with_geography(sales_df, orders, customers)` | Enrich with customer state |
| `build_review_delivery_data(sales_df, reviews)` | Compute delivery speed and merge reviews |
| `categorize_delivery_speed(days)` | Map days to '1-3 days', '4-7 days', or '8+ days' |
| `get_period_label(year, month)` | Human-readable period string for chart titles |

### business_metrics.py

Pure calculation functions — no plotting or I/O. Key functions:

| Function | Description |
|----------|-------------|
| `total_revenue(sales_df)` | Sum of item prices |
| `revenue_growth(current_df, prior_df)` | Period-over-period revenue growth rate |
| `monthly_revenue(sales_df)` | Revenue grouped by month |
| `monthly_revenue_growth(sales_df)` | Month-over-month growth rates |
| `average_order_value(sales_df)` | Mean revenue per unique order |
| `order_count(sales_df)` | Count of unique orders |
| `aov_growth(current_df, prior_df)` | Change in average order value |
| `order_count_growth(current_df, prior_df)` | Change in order count |
| `revenue_by_category(sales_categories_df)` | Revenue ranked by product category |
| `revenue_by_state(sales_geo_df)` | Revenue ranked by customer state |
| `average_review_score(review_df)` | Mean customer review score |
| `review_score_distribution(review_df)` | Normalized distribution of scores 1-5 |
| `average_delivery_time(review_df)` | Mean days from purchase to delivery |
| `review_score_by_delivery_bucket(review_df)` | Mean score per delivery speed bucket |
| `order_status_distribution(orders_df)` | Normalized distribution of order statuses |
