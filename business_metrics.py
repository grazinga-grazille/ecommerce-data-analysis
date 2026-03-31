"""
business_metrics.py
-------------------
Business metric calculation functions for e-commerce analysis.

All functions are stateless: they accept pre-filtered DataFrames and return
scalar values or aggregated DataFrames. No plotting or I/O is performed here.
"""

import pandas as pd


# ---------------------------------------------------------------------------
# Revenue metrics
# ---------------------------------------------------------------------------

def total_revenue(sales_df: pd.DataFrame) -> float:
    """
    Calculate total revenue as the sum of item prices.

    Parameters
    ----------
    sales_df : pd.DataFrame
        Sales DataFrame with a 'price' column.

    Returns
    -------
    float
        Sum of all item prices.
    """
    return sales_df['price'].sum()


def revenue_growth(current_df: pd.DataFrame, prior_df: pd.DataFrame) -> float:
    """
    Calculate period-over-period revenue growth rate.

    Parameters
    ----------
    current_df : pd.DataFrame
        Sales DataFrame for the current period.
    prior_df : pd.DataFrame
        Sales DataFrame for the comparison (prior) period.

    Returns
    -------
    float
        Growth rate as a decimal (e.g. 0.15 for 15% growth).
        Returns NaN if prior revenue is zero.
    """
    current = total_revenue(current_df)
    prior   = total_revenue(prior_df)
    if prior == 0:
        return float('nan')
    return (current - prior) / prior


def monthly_revenue(sales_df: pd.DataFrame) -> pd.Series:
    """
    Calculate total revenue grouped by month.

    Parameters
    ----------
    sales_df : pd.DataFrame
        Sales DataFrame with 'month' and 'price' columns.

    Returns
    -------
    pd.Series
        Revenue indexed by month number (1-12), sorted ascending.
    """
    return sales_df.groupby('month')['price'].sum().sort_index()


def monthly_revenue_growth(sales_df: pd.DataFrame) -> pd.Series:
    """
    Calculate month-over-month revenue growth rate within a period.

    Parameters
    ----------
    sales_df : pd.DataFrame
        Sales DataFrame with 'month' and 'price' columns.

    Returns
    -------
    pd.Series
        Month-over-month growth rates. The first month is NaN.
    """
    return monthly_revenue(sales_df).pct_change()


# ---------------------------------------------------------------------------
# Order metrics
# ---------------------------------------------------------------------------

def average_order_value(sales_df: pd.DataFrame) -> float:
    """
    Calculate the average order value (revenue per unique order).

    Parameters
    ----------
    sales_df : pd.DataFrame
        Sales DataFrame with 'order_id' and 'price' columns.

    Returns
    -------
    float
        Mean total value across all unique orders.
    """
    return sales_df.groupby('order_id')['price'].sum().mean()


def order_count(sales_df: pd.DataFrame) -> int:
    """
    Count the number of unique orders.

    Parameters
    ----------
    sales_df : pd.DataFrame
        Sales DataFrame with an 'order_id' column.

    Returns
    -------
    int
        Number of distinct order IDs.
    """
    return sales_df['order_id'].nunique()


def aov_growth(current_df: pd.DataFrame, prior_df: pd.DataFrame) -> float:
    """
    Calculate the change in average order value between two periods.

    Parameters
    ----------
    current_df : pd.DataFrame
        Sales DataFrame for the current period.
    prior_df : pd.DataFrame
        Sales DataFrame for the comparison period.

    Returns
    -------
    float
        Growth rate as a decimal. Returns NaN if prior AOV is zero.
    """
    current = average_order_value(current_df)
    prior   = average_order_value(prior_df)
    if prior == 0:
        return float('nan')
    return (current - prior) / prior


def order_count_growth(current_df: pd.DataFrame, prior_df: pd.DataFrame) -> float:
    """
    Calculate the change in order count between two periods.

    Parameters
    ----------
    current_df : pd.DataFrame
        Sales DataFrame for the current period.
    prior_df : pd.DataFrame
        Sales DataFrame for the comparison period.

    Returns
    -------
    float
        Growth rate as a decimal. Returns NaN if prior count is zero.
    """
    current = order_count(current_df)
    prior   = order_count(prior_df)
    if prior == 0:
        return float('nan')
    return (current - prior) / prior


# ---------------------------------------------------------------------------
# Product metrics
# ---------------------------------------------------------------------------

def revenue_by_category(sales_categories_df: pd.DataFrame) -> pd.Series:
    """
    Calculate total revenue grouped by product category.

    Parameters
    ----------
    sales_categories_df : pd.DataFrame
        DataFrame with 'product_category_name' and 'price' columns.

    Returns
    -------
    pd.Series
        Revenue per category, sorted descending.
    """
    return (
        sales_categories_df
        .groupby('product_category_name')['price']
        .sum()
        .sort_values(ascending=False)
    )


# ---------------------------------------------------------------------------
# Geographic metrics
# ---------------------------------------------------------------------------

def revenue_by_state(sales_geo_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate total revenue grouped by customer state.

    Parameters
    ----------
    sales_geo_df : pd.DataFrame
        DataFrame with 'customer_state' and 'price' columns.

    Returns
    -------
    pd.DataFrame
        Columns ['customer_state', 'price'], sorted by revenue descending.
    """
    return (
        sales_geo_df
        .groupby('customer_state')['price']
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )


# ---------------------------------------------------------------------------
# Customer experience metrics
# ---------------------------------------------------------------------------

def average_review_score(review_df: pd.DataFrame) -> float:
    """
    Calculate the mean customer review score.

    Parameters
    ----------
    review_df : pd.DataFrame
        DataFrame with a 'review_score' column.

    Returns
    -------
    float
        Mean review score.
    """
    return review_df['review_score'].mean()


def review_score_distribution(review_df: pd.DataFrame) -> pd.Series:
    """
    Calculate the normalized frequency distribution of review scores.

    Parameters
    ----------
    review_df : pd.DataFrame
        DataFrame with a 'review_score' column.

    Returns
    -------
    pd.Series
        Proportion of each score (1-5), sorted by score ascending.
    """
    return review_df['review_score'].value_counts(normalize=True).sort_index()


def average_delivery_time(review_df: pd.DataFrame) -> float:
    """
    Calculate mean delivery time in days.

    Parameters
    ----------
    review_df : pd.DataFrame
        DataFrame with a 'delivery_speed' column (integer days).

    Returns
    -------
    float
        Mean number of days from purchase to delivery.
    """
    return review_df['delivery_speed'].mean()


def review_score_by_delivery_bucket(review_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate mean review score grouped by delivery time bucket.

    Parameters
    ----------
    review_df : pd.DataFrame
        DataFrame with 'delivery_time' (bucket string) and 'review_score' columns.

    Returns
    -------
    pd.DataFrame
        Columns ['delivery_time', 'review_score'] with mean score per bucket.
    """
    return (
        review_df
        .groupby('delivery_time')['review_score']
        .mean()
        .reset_index()
        .rename(columns={'review_score': 'avg_review_score'})
    )


def order_status_distribution(orders_df: pd.DataFrame) -> pd.Series:
    """
    Calculate the normalized distribution of order statuses.

    Parameters
    ----------
    orders_df : pd.DataFrame
        Orders DataFrame filtered to the relevant period,
        with an 'order_status' column.

    Returns
    -------
    pd.Series
        Proportion of each order status, sorted by frequency descending.
    """
    return orders_df['order_status'].value_counts(normalize=True)
