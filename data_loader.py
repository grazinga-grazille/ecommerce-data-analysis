"""
data_loader.py
--------------
Functions for loading, cleaning, and preparing e-commerce datasets for analysis.

All functions are pure: they accept DataFrames (or paths) and return new DataFrames
without mutating inputs. Call them in sequence from the notebook to build the
analysis-ready datasets.
"""

import os
import calendar

import pandas as pd


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_raw_data(data_dir: str) -> dict:
    """
    Load all raw CSV datasets from the specified directory.

    Parameters
    ----------
    data_dir : str
        Path to the directory containing the CSV files.

    Returns
    -------
    dict
        Dictionary with dataset names as keys and DataFrames as values.
        Keys: 'orders', 'order_items', 'products', 'customers', 'reviews', 'payments'
    """
    file_map = {
        'orders':      'orders_dataset.csv',
        'order_items': 'order_items_dataset.csv',
        'products':    'products_dataset.csv',
        'customers':   'customers_dataset.csv',
        'reviews':     'order_reviews_dataset.csv',
        'payments':    'order_payments_dataset.csv',
    }

    data = {}
    for name, filename in file_map.items():
        filepath = os.path.join(data_dir, filename)
        data[name] = pd.read_csv(filepath)

    return data


# ---------------------------------------------------------------------------
# Cleaning & type coercion
# ---------------------------------------------------------------------------

def parse_datetime_columns(orders: pd.DataFrame) -> pd.DataFrame:
    """
    Parse all timestamp columns in the orders DataFrame to datetime objects.

    Parameters
    ----------
    orders : pd.DataFrame
        Raw orders DataFrame.

    Returns
    -------
    pd.DataFrame
        Orders DataFrame with datetime columns parsed (originals overwritten).
    """
    datetime_cols = [
        'order_purchase_timestamp',
        'order_approved_at',
        'order_delivered_carrier_date',
        'order_delivered_customer_date',
        'order_estimated_delivery_date',
    ]
    orders = orders.copy()
    for col in datetime_cols:
        if col in orders.columns:
            orders[col] = pd.to_datetime(orders[col])
    return orders


# ---------------------------------------------------------------------------
# Merging & feature engineering
# ---------------------------------------------------------------------------

def build_sales_data(orders: pd.DataFrame, order_items: pd.DataFrame) -> pd.DataFrame:
    """
    Merge order items with orders to create a unified sales DataFrame.

    Parameters
    ----------
    orders : pd.DataFrame
        Orders dataset with datetime columns already parsed.
    order_items : pd.DataFrame
        Order items dataset.

    Returns
    -------
    pd.DataFrame
        Merged sales DataFrame with order and item details.
    """
    return pd.merge(
        left=order_items[['order_id', 'order_item_id', 'product_id', 'price']],
        right=orders[['order_id', 'order_status', 'order_purchase_timestamp',
                      'order_delivered_customer_date']],
        on='order_id',
    )


def filter_delivered_orders(sales_data: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only rows where the order was successfully delivered.

    Parameters
    ----------
    sales_data : pd.DataFrame
        Merged sales DataFrame.

    Returns
    -------
    pd.DataFrame
        Subset where order_status == 'delivered'.
    """
    return sales_data[sales_data['order_status'] == 'delivered'].copy()


def add_temporal_features(
    df: pd.DataFrame,
    timestamp_col: str = 'order_purchase_timestamp',
) -> pd.DataFrame:
    """
    Add integer 'year' and 'month' columns derived from a timestamp column.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the timestamp column.
    timestamp_col : str
        Name of the column to extract year and month from.

    Returns
    -------
    pd.DataFrame
        DataFrame with added 'year' and 'month' columns.
    """
    df = df.copy()
    df['year']  = df[timestamp_col].dt.year
    df['month'] = df[timestamp_col].dt.month
    return df


def filter_by_period(df: pd.DataFrame, year: int, month: int = None) -> pd.DataFrame:
    """
    Filter a DataFrame to a specific year, and optionally a specific month.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'year' and 'month' columns (added by add_temporal_features).
    year : int
        Calendar year to filter on.
    month : int or None
        Month number (1-12) to filter on. Pass None to include all months.

    Returns
    -------
    pd.DataFrame
        Filtered copy of the input DataFrame.
    """
    result = df[df['year'] == year].copy()
    if month is not None:
        result = result[result['month'] == month]
    return result


# ---------------------------------------------------------------------------
# Domain-specific enrichment
# ---------------------------------------------------------------------------

def build_sales_with_categories(
    sales_df: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    """
    Enrich sales data with product category names.

    Parameters
    ----------
    sales_df : pd.DataFrame
        Sales DataFrame with a 'product_id' column.
    products : pd.DataFrame
        Products dataset with 'product_id' and 'product_category_name'.

    Returns
    -------
    pd.DataFrame
        Sales rows enriched with 'product_category_name'.
    """
    return pd.merge(
        left=products[['product_id', 'product_category_name']],
        right=sales_df[['product_id', 'price']],
        on='product_id',
    )


def build_sales_with_geography(
    sales_df: pd.DataFrame,
    orders: pd.DataFrame,
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """
    Enrich sales data with customer geographic information (state).

    Parameters
    ----------
    sales_df : pd.DataFrame
        Sales DataFrame with 'order_id' and 'price' columns.
    orders : pd.DataFrame
        Orders dataset with 'order_id' and 'customer_id'.
    customers : pd.DataFrame
        Customers dataset with 'customer_id' and 'customer_state'.

    Returns
    -------
    pd.DataFrame
        Sales rows enriched with 'customer_state'.
    """
    with_customer = pd.merge(
        left=sales_df[['order_id', 'price']],
        right=orders[['order_id', 'customer_id']],
        on='order_id',
    )
    return pd.merge(
        left=with_customer,
        right=customers[['customer_id', 'customer_state']],
        on='customer_id',
    )


def build_review_delivery_data(
    sales_df: pd.DataFrame,
    reviews: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute delivery speed and merge with review scores for delivered orders.

    Parameters
    ----------
    sales_df : pd.DataFrame
        Sales DataFrame for delivered orders. Must contain
        'order_purchase_timestamp' and 'order_delivered_customer_date'
        as datetime columns.
    reviews : pd.DataFrame
        Order reviews dataset with 'order_id' and 'review_score'.

    Returns
    -------
    pd.DataFrame
        Deduplicated DataFrame with columns:
        'order_id', 'delivery_speed' (int, days), 'review_score' (int).
    """
    df = sales_df.copy()
    df['delivery_speed'] = (
        df['order_delivered_customer_date'] - df['order_purchase_timestamp']
    ).dt.days

    df = df.merge(reviews[['order_id', 'review_score']], on='order_id')
    return df[['order_id', 'delivery_speed', 'review_score']].drop_duplicates()


def categorize_delivery_speed(days: int) -> str:
    """
    Map a delivery duration to a human-readable time bucket.

    Parameters
    ----------
    days : int
        Number of calendar days from purchase to delivery.

    Returns
    -------
    str
        One of '1-3 days', '4-7 days', or '8+ days'.
    """
    if days <= 3:
        return '1-3 days'
    if days <= 7:
        return '4-7 days'
    return '8+ days'


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def get_period_label(year: int, month: int = None) -> str:
    """
    Return a human-readable label for the analysis period.

    Parameters
    ----------
    year : int
        Calendar year.
    month : int or None
        Month number (1-12). Pass None for a full-year label.

    Returns
    -------
    str
        E.g. '2023' or 'January 2023'.
    """
    if month is None:
        return str(year)
    return f"{calendar.month_name[month]} {year}"
