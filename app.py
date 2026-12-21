import time
import re
import html

import matplotlib.pyplot as plt
import numpy as np
import ollama
import pandas as pd
import streamlit as st

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Prompt Driven Analytics", page_icon="📊", layout="wide")
MODEL_NAME = "gemma3"

# ============================================================
# STYLING - SPACIOUS, MODERN DASHBOARD UI
# ============================================================
st.markdown("""
<style>
:root { --ink:#172554; --muted:#64748b; --line:#e2e8f0; --surface:#fff; }
.stApp {
  background: radial-gradient(ellipse at top left,#e8efff 0%,transparent 34%),
              linear-gradient(180deg,#f7f9ff 0%,#f8fafc 55%,#eef2f8 100%);
  color:#172033;
}
/* Extra top spacing keeps the page heading fully visible. */
.block-container { max-width:1480px; padding-top:3.8rem !important; padding-bottom:4rem !important; }
header[data-testid="stHeader"] { background:rgba(247,249,255,.82); }
.hero-panel {
  background:linear-gradient(120deg,rgba(255,255,255,.99),rgba(239,244,255,.97));
  border:1px solid #dce5f5; border-radius:22px;
  padding:25px 29px 17px; margin:0 0 28px;
  box-shadow:0 12px 35px rgba(35,62,120,.08);
}
.main-title {
  display:block; width:100%; box-sizing:border-box; overflow:visible;
  text-align:left; font-size:clamp(30px,3.2vw,42px); font-weight:850;
  line-height:1.4; letter-spacing:-1.2px; color:#14213d;
  margin:0 0 9px; padding:7px 0 4px;
}
.subtitle { text-align:left; color:#64748b; font-size:15px; line-height:1.7; margin:0 0 8px; }
.section-title {
  font-size:22px; font-weight:800; line-height:1.45; color:#172554;
  margin-top:32px; margin-bottom:12px; padding-top:4px;
}
.answer-box {
  background:#fff; border:1px solid #dbe3ef; border-left:5px solid #4169e1;
  border-radius:16px; padding:20px 22px; font-size:16px; line-height:1.75;
  box-shadow:0 8px 24px rgba(15,23,42,.055);
}
[data-testid="stMetric"] {
  background:linear-gradient(145deg,#fff,#f5f8ff); padding:19px;
  border-radius:17px; border:1px solid #e0e7f2;
  box-shadow:0 7px 22px rgba(15,23,42,.055); min-height:118px;
}
[data-testid="stMetricLabel"] { color:#64748b; font-weight:700; }
[data-testid="stMetricValue"] { color:#172554; font-weight:850; }
.stButton > button {
  border-radius:12px; min-height:45px; font-weight:700;
  border:1px solid #d7dfeb; transition:all .18s ease;
}
.stButton > button:hover { border-color:#7892df; transform:translateY(-1px); }
.stButton > button[kind="primary"] {
  background:linear-gradient(100deg,#2445a5,#5278e6); border:0; color:#fff;
}
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"],
.stMultiSelect div[data-baseweb="select"] { border-radius:11px; }
[data-testid="stFileUploader"] {
  background:rgba(255,255,255,.92); border:1.5px dashed #9aadd0;
  border-radius:17px; padding:16px;
}
[data-testid="stDataFrame"] {
  border:1px solid #e2e8f0; border-radius:14px; overflow:hidden;
  box-shadow:0 5px 18px rgba(15,23,42,.035);
}
[data-testid="stAlert"] { border-radius:13px; }
hr { border-color:#e2e8f0; }
@media (max-width:700px) {
  .block-container { padding-top:2.2rem !important; }
  .hero-panel { padding:19px 17px 14px; }
  .main-title { font-size:29px; }
}
</style>
""", unsafe_allow_html=True)
st.markdown('<div class="hero-panel"><div class="main-title">📊 Prompt Driven Analytics</div><div class="subtitle">Turn your CSV data into clear business insights with dynamic KPIs, natural-language questions and interactive visualizations.</div></div>', unsafe_allow_html=True)

# ============================================================
# SESSION STATE
# ============================================================
for key, default in {"df": None, "history": [], "dataset_name": None}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ============================================================
# HELPERS
# ============================================================
def clean_text(value):
    return re.sub(r"\s+", " ", str(value).strip().lower())

def normalized_column_map(df):
    return {str(c).strip().lower(): c for c in df.columns}

def find_column(df, names):
    # Match exact names first, then normalized names (ignoring spaces,
    # underscores, hyphens and punctuation) to handle CSV header variations.
    cols = normalized_column_map(df)
    for name in names:
        if name.lower() in cols:
            return cols[name.lower()]

    def normalize(value):
        return re.sub(r"[^a-z0-9]", "", str(value).lower())

    normalized_cols = {normalize(c): c for c in df.columns}
    for name in names:
        key = normalize(name)
        if key in normalized_cols:
            return normalized_cols[key]
    return None

def format_number(value):
    if pd.isna(value):
        return "N/A"
    try:
        value = float(value)
        return f"{int(value):,}" if value.is_integer() else f"{value:,.2f}"
    except (TypeError, ValueError):
        return str(value)

def prepare_dataframe(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file, low_memory=False)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding="latin-1", low_memory=False)
    df.columns = df.columns.astype(str).str.strip()

    for col in ["Amount", "Profit", "Quantity", "Monthly Salary", "Salary"]:
        actual = find_column(df, [col])
        if actual:
            df[actual] = pd.to_numeric(
                df[actual].astype(str).str.replace(",", "", regex=False), errors="coerce"
            )

    funding_source = find_column(df, ["Amount in USD"])
    if funding_source:
        cleaned = (df[funding_source].astype(str)
                   .str.replace(",", "", regex=False)
                   .str.replace("$", "", regex=False)
                   .str.replace("USD", "", regex=False).str.strip())
        df["Amount Numeric"] = pd.to_numeric(cleaned, errors="coerce")

    # Convert text columns only when at least 90% of non-empty values parse as numbers.
    for col in df.columns:
        if df[col].dtype == "object":
            raw = df[col].astype(str).str.replace(",", "", regex=False).str.strip()
            numeric = pd.to_numeric(raw, errors="coerce")
            count = df[col].notna().sum()
            if count and numeric.notna().sum() / count >= 0.90:
                df[col] = numeric
    return df


def add_generic_natural_language_answers(df, question):
    """Handle common group-by, comparison, ranking and contribution prompts."""
    q = clean_text(question)
    columns = list(df.columns)

    def resolve_mentioned_column():
        # Prefer longest column names to avoid matching a short name first.
        for column in sorted(columns, key=lambda item: len(str(item)), reverse=True):
            name = clean_text(column)
            if name and name in q:
                return column
        aliases = {
            "sales": ["sales", "revenue", "sales amount", "order amount"],
            "profit": ["profit", "net profit"],
            "quantity": ["quantity", "units sold"],
            "funding": ["funding", "investment amount"],
            "salary": ["salary", "monthly salary"],
        }
        for column in columns:
            name = clean_text(column)
            for alias, terms in aliases.items():
                if name == alias and any(term in q for term in terms):
                    return column
        return None

    # Generic "compare <metric> by <group column>".
    metric_col = resolve_mentioned_column()
    group_col = None
    by_match = re.search(r"\bby\s+(.+?)(?:\s+and\s+|\s+for\s+|$)", q)
    if by_match:
        wanted = by_match.group(1).strip(" ?.")
        for column in sorted(columns, key=lambda item: len(str(item)), reverse=True):
            if clean_text(column) == wanted or clean_text(column) in wanted:
                group_col = column
                break

    if group_col is None:
        for column in columns:
            col_name = clean_text(column)
            if col_name and (f"by {col_name}" in q or f"per {col_name}" in q):
                group_col = column
                break

    if metric_col is not None and group_col is not None and metric_col != group_col:
        values = pd.to_numeric(
            df[metric_col].astype(str).str.replace(",", "", regex=False),
            errors="coerce"
        )
        temp = pd.DataFrame({"_group": df[group_col], "_value": values}).dropna()
        if not temp.empty:
            grouped = temp.groupby("_group")["_value"]
            if any(word in q for word in ["average", "mean"]):
                result = grouped.mean().sort_values(ascending=False)
                label = "average"
            else:
                result = grouped.sum().sort_values(ascending=False)
                label = "total"
            if any(word in q for word in ["top", "highest", "most", "best", "compare", "comparison"]):
                top_match = re.search(r"\btop\s+(\d+)\b", q)
                n = min(int(top_match.group(1)), 50) if top_match else 10
                result = result.head(n)
            return f"{label.title()} {metric_col} by {group_col}: " + "; ".join(
                f"{name}: {format_number(value)}" for name, value in result.items()
            ) + "."

    # Generic percentage contribution: "percentage contribution of sales by category".
    if any(word in q for word in ["percentage contribution", "percent contribution", "share of total"]):
        if metric_col is not None and group_col is not None:
            values = pd.to_numeric(df[metric_col], errors="coerce")
            total = values.sum()
            if total:
                temp = pd.DataFrame({"_group": df[group_col], "_value": values}).dropna()
                shares = (temp.groupby("_group")["_value"].sum() / total * 100).sort_values(ascending=False)
                return f"Percentage contribution of {metric_col} by {group_col}: " + "; ".join(
                    f"{name}: {value:.2f}%" for name, value in shares.items()
                ) + "."

    return None


def get_pandas_answer(df, question):
    q = clean_text(question)

    # Cross-dataset question support: Order Details, Startup Funding, Job Market.
    # Resolve common column-name variations without assuming every dataset has every field.
    def col(*names):
        return find_column(df, list(names))

    sales_col = col("Amount", "Sales", "Sales Amount", "Order Amount", "Total Sales", "Revenue", "Net Sales")
    profit_field = col("Profit")
    qty_col = col("Quantity")
    salary_col = col("Monthly Salary", "Salary", "Average Salary")
    funding_col = col("Amount Numeric", "Amount in USD", "Funding Amount", "Amount")
    startup_col = col("Startup Name", "Company Name", "Company")
    industry_col = col("Industry", "Industry Vertical", "Sector")
    city_col = col("City", "City Location", "City  Location", "Location")
    investment_col = col("Investment Type", "InvestmentType", "Funding Type")
    job_title_col = col("Job Title", "Job", "Role", "Designation")
    state_col = col("State", "Job State")

    def sum_by(group_column, value_column):
        if group_column is None or value_column is None:
            return None
        return df.groupby(group_column, dropna=True)[value_column].sum(min_count=1).dropna()

    def top_counts(column, n=10):
        if column is None:
            return None
        return df[column].dropna().astype(str).value_counts().head(n)

    def format_ranked(series):
        return "; ".join(f"{name}: {format_number(value)}" for name, value in series.items())

    # Explicit Order Details ranking/comparison handlers.
    # These run before broad/generic rules so that "top N" and ranking
    # questions are always grouped and sorted using the requested metric.
    category_field = col("Category", "Product Category", "Product_Category", "ProductCategory", "Item Category")
    subcategory_field = col("Sub-Category", "Sub Category", "Subcategory")
    product_field = col("Product Name", "Product", "Item Name")

    def numeric_series(column):
        return pd.to_numeric(df[column], errors="coerce") if column is not None else None

    def grouped_sum(group_field, value_field):
        values = numeric_series(value_field)
        if group_field is None or values is None:
            return None
        temp = pd.DataFrame({"_group": df[group_field], "_value": values})
        return temp.dropna(subset=["_group", "_value"]).groupby("_group")["_value"].sum().sort_values(ascending=False)

    # Resolve requested group and metric for top-N/ranking questions.
    requested_group = subcategory_field if any(x in q for x in ["sub-category", "sub category", "subcategory"]) else category_field
    requested_metric = profit_field if "profit" in q else sales_col if any(x in q for x in ["sales", "revenue", "amount"]) else None
    top_match = re.search(r"\btop\s+(\d+)\b", q)
    if top_match and ("category" in q or "sub-category" in q or "subcategory" in q):
        n = min(int(top_match.group(1)), 50)
        is_subcategory = any(x in q for x in ["sub-category", "sub category", "subcategory"])
        group_field = subcategory_field if is_subcategory else category_field
        metric_field = profit_field if "profit" in q else sales_col
        if group_field is None:
            return (
                "I cannot calculate this ranking because no Category column was found. "
                f"Available columns: {list(df.columns)}"
            )
        if metric_field is None:
            return (
                "I cannot calculate this ranking because no numeric Sales/Amount column was found. "
                f"Available columns: {list(df.columns)}"
            )
        grouped = grouped_sum(group_field, metric_field)
        if grouped is not None and not grouped.empty:
            label = "sub-categories" if is_subcategory else "categories"
            metric_label = "profit" if "profit" in q else "sales"
            ranked = grouped.head(n)
            return f"Top {len(ranked)} {label} by {metric_label}: " + format_ranked(ranked) + "."
        return f"The {metric_field} column does not contain usable numeric values for this ranking."

    if top_match and "product" in q and product_field is not None:
        n = min(int(top_match.group(1)), 50)
        grouped = grouped_sum(product_field, requested_metric or sales_col)
        if grouped is not None and not grouped.empty:
            return f"Top {min(n, len(grouped))} products by sales: " + format_ranked(grouped.head(n)) + "."

    if any(x in q for x in ["rank categories", "ranking categories", "rank category"]):
        metric = profit_field if "profit" in q else sales_col
        grouped = grouped_sum(category_field, metric)
        if grouped is not None and not grouped.empty:
            metric_label = "profit" if metric == profit_field else "sales"
            return f"Category ranking by total {metric_label}: " + "; ".join(
                f"{i}. {name}: {format_number(value)}" for i, (name, value) in enumerate(grouped.items(), 1)
            ) + "."

    if "high sales" in q and "low profit" in q:
        sales_by_category = grouped_sum(category_field, sales_col)
        profit_by_category = grouped_sum(category_field, profit_field)
        if sales_by_category is not None and profit_by_category is not None:
            comparison = pd.concat([sales_by_category.rename("Sales"), profit_by_category.rename("Profit")], axis=1).dropna()
            flagged = comparison[(comparison["Sales"] >= comparison["Sales"].median()) &
                                 (comparison["Profit"] <= comparison["Profit"].median())]
            if not flagged.empty:
                return "Categories with relatively high sales but low profit: " + "; ".join(
                    f"{name} (sales: {format_number(row['Sales'])}, profit: {format_number(row['Profit'])})"
                    for name, row in flagged.iterrows()
                ) + "."
            return "No category meets the relative high-sales and low-profit criteria (sales at/above median and profit at/below median)."

    if "negative profit" in q or "negative total profit" in q:
        group_field = subcategory_field if "sub" in q else category_field
        grouped = grouped_sum(group_field, profit_field)
        if grouped is not None:
            losses = grouped[grouped < 0].sort_values()
            label = "sub-categories" if group_field == subcategory_field else "categories"
            if not losses.empty:
                return f"{label.capitalize()} with negative total profit: " + format_ranked(losses) + "."
            return f"No {label} have negative total profit."

    # Dataset row-count questions (including "total number of job records").
    if any(term in q for term in [
        "total number of job records", "total number of records", "total records",
        "total number of rows", "how many rows", "number of rows",
        "how many records", "number of records", "row count", "job records"
    ]):
        return f"The dataset contains {len(df):,} records."

    # Order Details: sales, profit, order amount, quantity.
    if sales_col is not None and any(term in q for term in [
        "total sales", "total sales amount", "total revenue", "sum of sales"
    ]):
        return f"Total sales amount: {format_number(pd.to_numeric(df[sales_col], errors='coerce').sum())}."

    if profit_field is not None and any(term in q for term in [
        "total profit", "sum of profit", "overall profit"
    ]):
        return f"Total profit: {format_number(pd.to_numeric(df[profit_field], errors='coerce').sum())}."

    if sales_col is not None and any(term in q for term in ["average order amount", "average order value"]):
        return f"Average order amount: {format_number(pd.to_numeric(df[sales_col], errors='coerce').mean())}."

    if "highest quantity" in q or "most quantity" in q or "quantity sold" in q and "highest" in q:
        category_field = col("Category")
        if category_field is not None and qty_col is not None:
            totals = sum_by(category_field, qty_col)
            if totals is not None and not totals.empty:
                return f"{totals.idxmax()} has the highest total quantity sold: {format_number(totals.max())}."

    if "highest sales" in q or "most sales" in q:
        category_field = col("Category")
        if category_field is not None and sales_col is not None:
            totals = sum_by(category_field, sales_col)
            if totals is not None and not totals.empty:
                return f"{totals.idxmax()} has the highest total sales: {format_number(totals.max())}."

    if "lowest profit" in q and col("Sub-Category", "Sub Category", "Subcategory") is not None and profit_field is not None:
        sub_field = col("Sub-Category", "Sub Category", "Subcategory")
        totals = sum_by(sub_field, profit_field)
        if totals is not None and not totals.empty:
            return f"{totals.idxmin()} has the lowest total profit: {format_number(totals.min())}."

    if "compare sales and profit by category" in q or ("sales and profit" in q and "category" in q):
        category_field = col("Category")
        if category_field is not None and sales_col is not None and profit_field is not None:
            sales = sum_by(category_field, sales_col)
            profits = sum_by(category_field, profit_field)
            comparison = pd.DataFrame({"Sales": sales, "Profit": profits}).dropna()
            if not comparison.empty:
                return "Sales and profit by category: " + "; ".join(
                    f"{name} (sales: {format_number(row['Sales'])}, profit: {format_number(row['Profit'])})"
                    for name, row in comparison.iterrows()
                ) + "."

    if "contributes the most to total profit" in q or "most to total profit" in q:
        category_field = col("Category")
        if category_field is not None and profit_field is not None:
            totals = sum_by(category_field, profit_field)
            if totals is not None and not totals.empty:
                return f"{totals.idxmax()} contributes the most to total profit: {format_number(totals.max())}."

    # Startup funding analysis.
    if any(term in q for term in ["total startup funding", "total funding", "total investment amount", "total funding amount"]):
        if funding_col is not None:
            values = pd.to_numeric(df[funding_col], errors="coerce")
            return f"Total startup funding: {format_number(values.sum())}."
        return "A numeric funding amount column is not available in this dataset."

    if any(term in q for term in ["highest funding", "highest funded", "most funding", "largest funding"]):
        if startup_col is not None and funding_col is not None:
            values = pd.to_numeric(df[funding_col], errors="coerce")
            valid = df.assign(_funding_value=values).dropna(subset=["_funding_value", startup_col])
            if not valid.empty:
                row = valid.loc[valid["_funding_value"].idxmax()]
                return f"{row[startup_col]} received the highest recorded funding: {format_number(row['_funding_value'])}."

    if any(term in q for term in ["industry received the most funding", "most funded industry", "highest funding by industry"]):
        if industry_col is not None and funding_col is not None:
            totals = sum_by(industry_col, funding_col)
            if totals is not None and not totals.empty:
                return f"{totals.idxmax()} received the most funding: {format_number(totals.max())}."

    if any(term in q for term in ["city has the highest number of startups", "most startups", "highest number of startups"]):
        if city_col is not None:
            counts = top_counts(city_col, 1)
            if counts is not None and not counts.empty:
                return f"{counts.index[0]} has the highest number of startups: {int(counts.iloc[0]):,}."

    if any(term in q for term in ["average funding", "average funding amount"]):
        if funding_col is not None:
            return f"Average funding amount: {format_number(pd.to_numeric(df[funding_col], errors='coerce').mean())}."

    if any(term in q for term in ["investment type is most common", "most common investment type", "most frequent investment type"]):
        if investment_col is not None:
            counts = top_counts(investment_col, 1)
            if counts is not None and not counts.empty:
                return f"The most common investment type is {counts.index[0]} ({int(counts.iloc[0]):,} records)."

    if "top 10 funded startups" in q or "top funded startups" in q:
        if startup_col is not None and funding_col is not None:
            totals = sum_by(startup_col, funding_col)
            if totals is not None and not totals.empty:
                return "Top funded startups: " + format_ranked(totals.sort_values(ascending=False).head(10)) + "."

    if "compare funding across industries" in q or "funding across industries" in q:
        if industry_col is not None and funding_col is not None:
            totals = sum_by(industry_col, funding_col)
            if totals is not None and not totals.empty:
                return "Total funding by industry: " + format_ranked(totals.sort_values(ascending=False)) + "."

    if "city received the highest total funding" in q or "highest total funding by city" in q:
        if city_col is not None and funding_col is not None:
            totals = sum_by(city_col, funding_col)
            if totals is not None and not totals.empty:
                return f"{totals.idxmax()} received the highest total funding: {format_number(totals.max())}."

    if "missing funding" in q or "startups with missing funding" in q:
        if funding_col is not None:
            missing = df[funding_col].isna()
            count = int(missing.sum())
            names = df.loc[missing, startup_col].dropna().astype(str).head(10).tolist() if startup_col else []
            detail = f" Examples: {', '.join(names)}." if names else ""
            return f"{count:,} records have missing funding amounts.{detail}"

    # Job market analysis.
    if any(term in q for term in ["job title appears most frequently", "most frequent job title", "most common job title", "job title is most common"]):
        if job_title_col is not None:
            counts = top_counts(job_title_col, 1)
            if counts is not None and not counts.empty:
                return f"{counts.index[0]} appears most frequently ({int(counts.iloc[0]):,} records)."

    if any(term in q for term in ["location has the highest number of jobs", "most jobs by location", "highest number of jobs by location"]):
        if city_col is not None:
            counts = top_counts(city_col, 1)
            if counts is not None and not counts.empty:
                return f"{counts.index[0]} has the highest number of jobs ({int(counts.iloc[0]):,} records)."

    if any(term in q for term in ["state has the highest number of job", "highest number of job opportunities", "most job opportunities"]):
        if state_col is not None:
            counts = top_counts(state_col, 1)
            if counts is not None and not counts.empty:
                return f"{counts.index[0]} has the highest number of job records ({int(counts.iloc[0]):,})."

    if "top 10 job locations" in q or "top job locations" in q or "top 10 locations" in q:
        if city_col is not None:
            counts = top_counts(city_col, 10)
            if counts is not None and not counts.empty:
                return "Top job locations by record count: " + format_ranked(counts) + "."

    if "compare salaries across job titles" in q or "salary by job title" in q or "compare salary by job" in q:
        if job_title_col is not None and salary_col is not None:
            means = df.groupby(job_title_col)[salary_col].mean().dropna().sort_values(ascending=False)
            if not means.empty:
                return "Average salary by job title (top 10): " + format_ranked(means.head(10)) + "."

    if "highest average salary" in q and job_title_col is not None and salary_col is not None:
        means = df.groupby(job_title_col)[salary_col].mean().dropna().sort_values(ascending=False)
        if not means.empty:
            return f"{means.index[0]} has the highest average salary: {format_number(means.iloc[0])}."

    if "missing salary" in q or "missing salary values" in q:
        if salary_col is not None:
            missing = int(df[salary_col].isna().sum())
            return f"The {salary_col} column has {missing:,} missing salary values."

    if "salary distribution" in q and salary_col is not None:
        values = pd.to_numeric(df[salary_col], errors="coerce").dropna()
        if not values.empty:
            return (f"Salary distribution for {salary_col}: count={len(values):,}, "
                    f"mean={format_number(values.mean())}, median={format_number(values.median())}, "
                    f"minimum={format_number(values.min())}, maximum={format_number(values.max())}, "
                    f"25th percentile={format_number(values.quantile(.25))}, "
                    f"75th percentile={format_number(values.quantile(.75))}.")

    # Total and average salary questions.
    if salary_col is not None and any(term in q for term in ["average salary", "mean salary"]):
        return f"Average salary: {format_number(pd.to_numeric(df[salary_col], errors='coerce').mean())}."

    # Relationship between sales and profit.
    if any(term in q for term in ["relationship between sales amount and profit", "relationship between sales and profit"]):
        if sales_col is not None and profit_field is not None:
            correlation = df[[sales_col, profit_field]].corr(numeric_only=True).iloc[0, 1]
            return f"Pearson correlation between sales amount and profit: {correlation:.3f}."

    if any(x in q for x in ["how many rows", "number of rows", "how many records", "number of records", "row count"]):
        return f"The dataset contains {df.shape[0]:,} records."
    if any(x in q for x in ["how many columns", "number of columns", "column count"]):
        return f"The dataset contains {df.shape[1]} columns."
    if any(x in q for x in ["missing values", "missing data", "null values"]):
        return f"The dataset contains {int(df.isna().sum().sum()):,} missing cells."
    if "duplicate rows" in q or "duplicate records" in q:
        return f"The dataset contains {int(df.duplicated().sum()):,} duplicate rows."

    # Advanced grouped business analytics for Order Details-style datasets.
    category_col = find_column(df, ["Category"])
    subcategory_col = find_column(df, ["Sub-Category", "Sub Category", "Subcategory"])
    amount_col = find_column(df, ["Amount", "Sales", "Sales Amount"])
    profit_col = find_column(df, ["Profit"])
    quantity_col = find_column(df, ["Quantity"])

    def grouped_total(group_col, value_col):
        if group_col is None or value_col is None:
            return None
        return df.groupby(group_col)[value_col].sum(min_count=1).dropna()

    # Correlation analysis
    if any(term in q for term in ["correlation", "correlated", "relationship between"]):
        selected = [c for c in [amount_col, profit_col, quantity_col] if c is not None]
        if len(selected) >= 2:
            corr = df[selected].corr(numeric_only=True)
            if len(selected) == 2:
                return f"Correlation between {selected[0]} and {selected[1]}: {corr.iloc[0, 1]:.3f}."
            pairs = [(abs(corr.loc[a, b]), a, b, corr.loc[a, b])
                     for i, a in enumerate(selected) for b in selected[i + 1:]]
            _, a, b, value = max(pairs)
            return f"The strongest correlation is between {a} and {b}: {value:.3f}."

    # Overall statistical measures
    if "standard deviation" in q or "std deviation" in q:
        col = profit_col if "profit" in q else quantity_col if "quantity" in q else amount_col
        if col is not None:
            return f"Standard deviation of {col}: {format_number(df[col].std())}."
    if "coefficient of variation" in q:
        col = profit_col if "profit" in q else quantity_col if "quantity" in q else amount_col
        if col is not None and df[col].mean() != 0:
            value = df[col].std() / abs(df[col].mean()) * 100
            return f"Coefficient of variation for {col}: {value:.2f}%."
    if amount_col is not None and profit_col is not None and any(
        term in q for term in ["profit margin", "profit-to-sales", "profit to sales", "ratio of total profit"]
    ):
        sales, profit = df[amount_col].sum(), df[profit_col].sum()
        if sales:
            return f"Overall profit-to-sales ratio: {profit / sales * 100:.2f}%."
    if amount_col is not None and any(term in q for term in ["average order value", "average order amount"]):
        return f"Average order amount: {format_number(df[amount_col].mean())}."

    # Choose Category or Sub-Category for grouped questions
    use_sub = any(term in q for term in ["sub-category", "sub category", "subcategory"])
    group_col = subcategory_col if use_sub else category_col
    group_name = "sub-category" if use_sub else "category"
    metric_col = profit_col if "profit" in q else quantity_col if "quantity" in q else amount_col
    metric_name = "profit" if metric_col is profit_col else "quantity" if metric_col is quantity_col else "sales"

    if group_col is not None:
        grouped = grouped_total(group_col, metric_col)

        # Highest/lowest total by category or sub-category
        if grouped is not None and any(term in q for term in [
            "highest", "maximum", "most", "best", "lowest", "minimum", "least", "worst"
        ]):
            low = any(term in q for term in ["lowest", "minimum", "least", "worst"])
            ordered = grouped.sort_values(ascending=low)
            if not ordered.empty:
                return (f"{ordered.index[0]} has the {'lowest' if low else 'highest'} "
                        f"total {metric_name}: {format_number(ordered.iloc[0])}.")

        # Percentage contribution to total sales
        if grouped is not None and metric_col is amount_col and any(
            term in q for term in ["percentage", "percent", "contribution", "share"]
        ):
            total = df[amount_col].sum()
            if total:
                shares = (grouped / total * 100).sort_values(ascending=False)
                if any(term in q for term in ["highest", "most", "largest"]):
                    return f"{shares.index[0]} contributes the highest share of sales: {shares.iloc[0]:.2f}%."
                return "Sales contribution: " + "; ".join(
                    f"{name}: {value:.2f}%" for name, value in shares.items()
                ) + "."

        # Ranking by total metric
        if grouped is not None and any(term in q for term in ["rank", "ranking", "ranked"]):
            ranked = grouped.sort_values(ascending=False)
            return "Ranking: " + "; ".join(
                f"{i}. {name}: {format_number(value)}"
                for i, (name, value) in enumerate(ranked.items(), 1)
            ) + "."

        # Negative-profit groups
        if profit_col is not None and "profit" in q and any(
            term in q for term in ["negative", "loss", "losses"]
        ):
            losses = grouped_total(group_col, profit_col)
            losses = losses[losses < 0].sort_values() if losses is not None else pd.Series(dtype=float)
            if not losses.empty:
                return "Groups with negative total profit: " + "; ".join(
                    f"{name}: {format_number(value)}" for name, value in losses.items()
                ) + "."
            return f"No {group_name}s have negative total profit."

        # Average metric by group
        if metric_col is not None and any(term in q for term in ["average", "mean"]):
            means = df.groupby(group_col)[metric_col].mean().dropna().sort_values(ascending=False)
            if not means.empty:
                if any(term in q for term in ["highest", "maximum", "most"]):
                    return f"{means.index[0]} has the highest average {metric_name}: {format_number(means.iloc[0])}."
                return f"Average {metric_name} by {group_name}: " + "; ".join(
                    f"{name}: {format_number(value)}" for name, value in means.items()
                ) + "."

        # High sales but relatively low profit by group
        if amount_col is not None and profit_col is not None and any(
            term in q for term in ["high sales", "low profit", "comparatively low"]
        ):
            sales = grouped_total(group_col, amount_col)
            profits = grouped_total(group_col, profit_col)
            comparison = pd.DataFrame({"Sales": sales, "Profit": profits}).dropna()
            if not comparison.empty:
                flagged = comparison[
                    (comparison["Sales"] >= comparison["Sales"].median()) &
                    (comparison["Profit"] <= comparison["Profit"].median())
                ]
                if not flagged.empty:
                    return "Groups with relatively high sales but lower profit: " + "; ".join(
                        f"{name} (sales {format_number(row['Sales'])}, profit {format_number(row['Profit'])})"
                        for name, row in flagged.iterrows()
                    ) + "."

        # Sales per unit by group
        if amount_col is not None and quantity_col is not None and any(
            term in q for term in ["sales-to-quantity", "sales to quantity", "sales per unit", "amount per unit"]
        ):
            sales = grouped_total(group_col, amount_col)
            quantities = grouped_total(group_col, quantity_col)
            ratios = (sales / quantities.replace(0, np.nan)).dropna().sort_values(ascending=False)
            if not ratios.empty:
                return f"{ratios.index[0]} has the highest sales-to-quantity ratio: {format_number(ratios.iloc[0])}."

    # Row-level high-sales/low-profit investigation
    if amount_col is not None and profit_col is not None and any(
        term in q for term in ["high sales but low profit", "high amount but low profit"]
    ):
        selected = df.loc[
            (df[amount_col] >= df[amount_col].quantile(0.75)) &
            (df[profit_col] <= df[profit_col].quantile(0.25)),
            [amount_col, profit_col]
        ].head(10)
        if not selected.empty:
            return "High-sales, low-profit records (up to 10): " + "; ".join(
                f"Amount {format_number(row[amount_col])}, Profit {format_number(row[profit_col])}"
                for _, row in selected.iterrows()
            ) + "."

    metric_groups = [
        (["Profit"], "profit"), (["Quantity"], "quantity"), (["Amount"], "amount"),
        (["Monthly Salary", "Salary"], "salary"), (["Amount Numeric"], "funding")
    ]
    for candidates, label in metric_groups:
        col = find_column(df, candidates)
        if not col or label not in q and not (label == "funding" and "investment" in q):
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        if any(x in q for x in ["average", "mean"]):
            return f"The average {label} is {format_number(series.mean())}."
        if any(x in q for x in ["maximum", "highest", "largest", "maximum value"]):
            return f"The maximum {label} is {format_number(series.max())}."
        if any(x in q for x in ["minimum", "lowest", "smallest"]):
            return f"The minimum {label} is {format_number(series.min())}."
        if any(x in q for x in ["total", "sum"]):
            return f"The total {label} is {format_number(series.sum())}."

    # Dataset-aware top-N questions.
    top_n_match = re.search(r"top\s+(\d+)", q)
    if top_n_match:
        n = min(int(top_n_match.group(1)), 50)
        target = None
        if "funded startup" in q or "funded startups" in q:
            target = sum_by(startup_col, funding_col)
        elif "job location" in q or "locations" in q:
            target = top_counts(city_col, n)
        elif "job title" in q:
            target = top_counts(job_title_col, n)
        elif "industry" in q:
            target = sum_by(industry_col, funding_col) if "fund" in q else top_counts(industry_col, n)
        elif "category" in q or "sub-category" in q or "subcategory" in q:
            group = col("Sub-Category", "Sub Category", "Subcategory") if "sub" in q else col("Category")
            metric = profit_field if "profit" in q else qty_col if "quantity" in q else sales_col
            target = sum_by(group, metric) if metric is not None else None
        elif "state" in q:
            target = top_counts(state_col, n)
        elif "location" in q or "city" in q:
            target = top_counts(city_col, n)
        if target is not None and not target.empty:
            if isinstance(target, pd.Series) and target.index.name is not None:
                target = target.sort_values(ascending=False).head(n)
            else:
                target = target.head(n)
            return "Top results: " + format_ranked(target) + "."

    text_fields = [
        (["Category"], "category"), (["Sub-Category", "Sub Category"], "sub-category"),
        (["State"], "state"), (["City Location", "City  Location", "Location"], "location"),
        (["Job Title"], "job title"), (["Industry Vertical"], "industry"), (["Startup Name"], "startup")
    ]
    for candidates, label in text_fields:
        col = find_column(df, candidates)
        if not col:
            continue
        if ("unique" in q or "how many" in q) and label in q:
            return f"There are {df[col].dropna().nunique():,} unique {label} values."
        if any(x in q for x in ["most frequent", "most common", "most popular"]) and label in q:
            modes = df[col].dropna().astype(str).mode()
            if not modes.empty:
                return f"The most frequent {label} is {modes.iloc[0]}."
    return None

def numeric_matrix(df):
    numeric = df.select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan)
    # Keep constant numeric columns too: they can still be valid KPI fields.
    numeric = numeric.dropna(axis=1, how="all")
    return numeric


def build_dynamic_kpis(df):
    """Create dataset-aware summary cards without assuming fixed column names."""
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    text_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    cards = [("Total records", format_number(len(df)), "Rows in uploaded dataset")]

    # Prefer recognizable business measures, otherwise use the first usable numeric field.
    priorities = [
        ("sales", "revenue", "turnover", "amount", "funding", "investment"),
        ("profit", "margin", "income", "earning"),
        ("salary", "wage", "price", "cost", "quantity", "units", "rating")
    ]
    used = set()
    ordered = []
    for words in priorities:
        for col in numeric_cols:
            name = str(col).lower()
            if col not in used and any(word in name for word in words):
                ordered.append(col)
                used.add(col)
    ordered.extend([c for c in numeric_cols if c not in used])

    for col in ordered[:2]:
        values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue
        name = str(col)
        lower = name.lower()
        if any(w in lower for w in ["salary", "wage", "price", "rating", "age"]):
            cards.append((f"Average {name}", format_number(values.mean()), f"Mean of {name}"))
        else:
            cards.append((f"Total {name}", format_number(values.sum()), f"Sum of {name}"))

    if text_cols:
        category_col = max(text_cols, key=lambda c: df[c].nunique(dropna=True))
        cards.append((f"Unique {category_col}", format_number(df[category_col].nunique(dropna=True)), "Distinct values"))
    else:
        cards.append(("Numeric fields", format_number(len(numeric_cols)), "Detected numeric columns"))

    missing_pct = (df.isna().sum().sum() / (df.shape[0] * df.shape[1]) * 100) if df.size else 0
    cards.append(("Missing data", f"{missing_pct:.1f}%", f"{int(df.isna().sum().sum()):,} missing cells"))
    return cards[:4]

# ============================================================
# DATASET UPLOAD
# ============================================================
st.markdown('<div class="section-title">📁 Upload Dataset</div>', unsafe_allow_html=True)
uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"], key="csv_uploader")
if uploaded_file is not None:
    try:
        st.session_state.df = prepare_dataframe(uploaded_file)
        st.session_state.dataset_name = uploaded_file.name
    except Exception as exc:
        st.error(f"Unable to read this CSV file: {exc}")

# ============================================================
# MAIN APPLICATION
# ============================================================
if st.session_state.df is not None:
    df = st.session_state.df
    st.caption(f"Loaded dataset: **{st.session_state.dataset_name or 'CSV file'}** · {df.shape[0]:,} rows · {df.shape[1]:,} columns")

    # Dataset-aware KPI overview: cards are derived from the uploaded columns.
    st.markdown('<div class="section-title">✨ Dataset KPI Overview</div>', unsafe_allow_html=True)
    st.caption("These summary cards adapt to the columns found in the uploaded CSV. They do not require fixed Sales, Profit or Quantity fields.")
    overview_cards = build_dynamic_kpis(df)
    overview_cols = st.columns(len(overview_cards))
    for card_col, (label, value, help_text) in zip(overview_cols, overview_cards):
        card_col.metric(label, value, help=help_text)

    st.markdown('<div class="section-title">📋 Data Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

    # --------------------------------------------------------
    # INTERACTIVE KPI DASHBOARD (user-controlled, not automatic)
    # --------------------------------------------------------
    st.markdown('<div class="section-title">🎛️ Interactive KPI Dashboard</div>', unsafe_allow_html=True)
    st.caption("Build a custom KPI from any numeric column. Filter the dataset, choose a calculation, set a target and inspect a category breakdown.")

    kpi_df = df.copy()
    categorical_cols = kpi_df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols_for_kpi = numeric_matrix(kpi_df).columns.tolist()

    # Let the user optionally filter records by one categorical field.
    filter_options = ["No Filter"] + categorical_cols
    selected_filter_col = st.selectbox(
        "Filter records by (optional)",
        filter_options,
        key="interactive_kpi_filter_column"
    )
    if selected_filter_col != "No Filter":
        available_values = sorted(
            kpi_df[selected_filter_col].dropna().astype(str).unique().tolist(),
            key=lambda value: value.lower()
        )
        selected_filter_values = st.multiselect(
            f"Select {selected_filter_col} values",
            options=available_values,
            default=available_values,
            key="interactive_kpi_filter_values"
        )
        kpi_df = kpi_df[
            kpi_df[selected_filter_col].astype(str).isin(selected_filter_values)
        ]

    if numeric_cols_for_kpi:
        kpi_control_1, kpi_control_2 = st.columns(2)
        with kpi_control_1:
            selected_kpi_metric = st.selectbox(
                "Choose a numeric KPI", numeric_cols_for_kpi,
                key="interactive_kpi_metric"
            )
        with kpi_control_2:
            selected_kpi_operation = st.selectbox(
                "Choose calculation", ["Total (Sum)", "Average", "Maximum", "Minimum", "Count"],
                key="interactive_kpi_operation"
            )

        kpi_values = pd.to_numeric(kpi_df[selected_kpi_metric], errors="coerce").dropna()
        if kpi_values.empty:
            st.warning("No numeric values are available for this KPI after applying the filter.")
        else:
            if selected_kpi_operation == "Total (Sum)":
                kpi_result = float(kpi_values.sum())
            elif selected_kpi_operation == "Average":
                kpi_result = float(kpi_values.mean())
            elif selected_kpi_operation == "Maximum":
                kpi_result = float(kpi_values.max())
            elif selected_kpi_operation == "Minimum":
                kpi_result = float(kpi_values.min())
            else:
                kpi_result = int(kpi_values.count())

            # Supporting context KPIs update with the same selected filter.
            kpi_total = float(kpi_values.sum())
            kpi_average = float(kpi_values.mean())
            kpi_maximum = float(kpi_values.max())
            kpi_minimum = float(kpi_values.min())
            metric_cards = st.columns(4)
            metric_cards[0].metric("Selected KPI", format_number(kpi_result), help=f"{selected_kpi_operation} of {selected_kpi_metric}")
            metric_cards[1].metric("Total", format_number(kpi_total))
            metric_cards[2].metric("Average", format_number(kpi_average))
            metric_cards[3].metric("Records used", f"{len(kpi_values):,}")

            st.markdown("#### 🎯 Target tracking")
            target_col_1, target_col_2 = st.columns([1, 2])
            with target_col_1:
                kpi_target = st.number_input(
                    f"Set target for {selected_kpi_metric}",
                    min_value=0.0, value=100000.0, step=1000.0,
                    key="interactive_kpi_target"
                )
            with target_col_2:
                if kpi_target > 0:
                    target_progress = max(0.0, min(1.0, float(kpi_result) / kpi_target))
                    st.metric("Selected KPI vs target", f"{(float(kpi_result) / kpi_target) * 100:.1f}%", delta=f"{format_number(float(kpi_result) - kpi_target)} from target")
                    st.progress(target_progress, text=f"{target_progress * 100:.1f}% of target achieved")
                else:
                    st.info("Enter a target greater than zero to see progress.")

            # Optional breakdown chart by a selected categorical field.
            if categorical_cols:
                st.markdown("#### 📊 KPI breakdown")
                breakdown_col = st.selectbox(
                    "Group KPI by", ["No breakdown"] + categorical_cols,
                    key="interactive_kpi_breakdown_column"
                )
                if breakdown_col != "No breakdown":
                    breakdown_df = kpi_df[[breakdown_col, selected_kpi_metric]].copy()
                    breakdown_df[selected_kpi_metric] = pd.to_numeric(
                        breakdown_df[selected_kpi_metric], errors="coerce"
                    )
                    breakdown_df = breakdown_df.dropna()
                    if not breakdown_df.empty:
                        breakdown = (
                            breakdown_df.groupby(breakdown_col)[selected_kpi_metric]
                            .sum().sort_values(ascending=False).head(15)
                        )
                        fig_kpi, ax_kpi = plt.subplots(figsize=(10, 4.5))
                        ax_kpi.bar(breakdown.index.astype(str), breakdown.values)
                        ax_kpi.set_title(f"{selected_kpi_metric} by {breakdown_col}")
                        ax_kpi.set_xlabel(breakdown_col)
                        ax_kpi.set_ylabel(selected_kpi_metric)
                        ax_kpi.tick_params(axis="x", labelrotation=40)
                        ax_kpi.grid(axis="y", alpha=0.25)
                        fig_kpi.tight_layout()
                        st.pyplot(fig_kpi, use_container_width=True)
                        plt.close(fig_kpi)
                        st.dataframe(
                            breakdown.rename("Total").reset_index(),
                            use_container_width=True, hide_index=True
                        )
                    else:
                        st.info("No valid data is available for this breakdown.")
    else:
        st.info("This dataset does not contain usable numeric columns for KPI calculations.")

    # --------------------------------------------------------
    # NATURAL-LANGUAGE QUESTIONS
    # --------------------------------------------------------
    st.markdown('<div class="section-title">💬 Ask a Question</div>', unsafe_allow_html=True)
    st.caption("Examples: What is the total sales amount? Which startup received the highest funding? Which state has the most job opportunities? Show the relationship between sales and profit?")
    with st.form("question_form", clear_on_submit=False):
        question = st.text_input("Enter your question", placeholder="Example: What is the maximum profit?")
        analyze = st.form_submit_button("🔍 Analyze", type="primary", use_container_width=True)

    if analyze:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            # Existing dataset-specific rules take priority. Generic query handling
            # is used only when those rules do not recognize the question.
            result = get_pandas_answer(df, question)
            if result is None:
                result = add_generic_natural_language_answers(df, question)
            start = time.time()
            try:
                prompt = (f"You are a concise business analyst. Explain this computed result without changing numbers or adding facts: {result}"
                          if result else
                          f"Do not guess. The available columns are {list(df.columns)}. This question is not supported by implemented calculations: {question}. Reply exactly: Required data not available in dataset.")
                response = ollama.chat(model=MODEL_NAME, messages=[{"role": "user", "content": prompt}], options={"temperature": 0})
                elapsed = time.time() - start
                answer = result if result else response["message"]["content"].strip()
                st.markdown('<div class="section-title">✨ Answer</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="answer-box">{html.escape(answer)}</div>', unsafe_allow_html=True)
                st.caption(f"⚡ Response time: {elapsed:.2f} seconds | Model: {MODEL_NAME}")
                st.session_state.history.append({"Question": question, "Answer": answer, "Response Time (s)": round(elapsed, 2)})
            except Exception as exc:
                st.error(f"Ollama error: {exc}")
                if result:
                    st.info(f"Pandas result: {result}")

    # --------------------------------------------------------
    # QUESTION HISTORY
    # --------------------------------------------------------
    if st.session_state.history:
        st.markdown('<div class="section-title">🕘 Question History</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
        if st.button("Clear question history"):
            st.session_state.history = []
            st.rerun()

    # --------------------------------------------------------
    # EXISTING BASIC CHARTING
    # --------------------------------------------------------
    st.markdown('<div class="section-title">📈 Data Visualization</div>', unsafe_allow_html=True)
    st.caption("Choose fields and chart options. Bar charts compare categories; line charts show ordered values; scatter charts show numeric relationships.")
    all_cols = df.columns.tolist()
    numeric_cols = numeric_matrix(df).columns.tolist()
    if all_cols and numeric_cols:
        vx1, vx2, vx3 = st.columns([1.2, 1.2, 1])
        with vx1:
            x_col = st.selectbox("X-axis / Category", options=all_cols, key="viz_x")
        with vx2:
            y_col = st.selectbox("Y-axis / Numeric value", options=numeric_cols, key="viz_y")
        with vx3:
            chart_type = st.selectbox("Chart type", ["Bar", "Line", "Scatter"], key="viz_type")
        max_points = st.slider("Maximum categories / points to display", 5, 100, 20, 5, key="viz_max_points")
        if st.button("📊 Generate Chart", type="primary", use_container_width=True):
            try:
                chart_df = df[[x_col, y_col]].copy()
                chart_df[y_col] = pd.to_numeric(chart_df[y_col], errors="coerce")
                chart_df = chart_df.dropna(subset=[x_col, y_col])
                if chart_df.empty:
                    st.warning("No valid rows are available for these selected columns.")
                elif chart_type == "Scatter":
                    x_numeric = pd.to_numeric(chart_df[x_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
                    chart_df = chart_df.loc[x_numeric.notna()].copy()
                    chart_df["_x"] = x_numeric.loc[x_numeric.notna()]
                    if chart_df.empty:
                        st.warning("Scatter charts require a numeric X-axis.")
                    else:
                        if len(chart_df) > max_points:
                            chart_df = chart_df.sample(max_points, random_state=42)
                        fig, ax = plt.subplots(figsize=(10, 5))
                        ax.scatter(chart_df["_x"], chart_df[y_col], alpha=0.75)
                        ax.set(xlabel=x_col, ylabel=y_col, title=f"{y_col} vs {x_col}")
                        ax.grid(True, alpha=0.25)
                        fig.tight_layout()
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                else:
                    grouped = chart_df.groupby(x_col, dropna=False)[y_col].mean().sort_values(ascending=False).head(max_points)
                    fig, ax = plt.subplots(figsize=(11, 5.5))
                    labels = grouped.index.astype(str)
                    if chart_type == "Bar":
                        ax.bar(labels, grouped.values)
                    else:
                        ax.plot(range(len(grouped)), grouped.values, marker="o")
                        ax.set_xticks(range(len(labels)))
                        ax.set_xticklabels(labels, rotation=45, ha="right")
                    ax.set(title=f"{chart_type} Chart: {y_col} by {x_col}", xlabel=x_col, ylabel=y_col)
                    ax.grid(axis="y", alpha=0.25)
                    if chart_type == "Bar":
                        ax.tick_params(axis="x", labelrotation=45)
                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
            except Exception as exc:
                st.error(f"Unable to generate chart: {exc}")
    else:
        st.info("At least one usable numeric column is needed for charts.")


else:
    st.info("Upload any CSV dataset to begin. Numeric columns power KPI calculations; categorical columns can be used for filtering and breakdowns.")
