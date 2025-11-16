import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
import warnings
import io

# pip install streamlit pandas numpy matplotlib seaborn scikit-learn
# streamlit run app.py

warnings.filterwarnings("ignore")
sns.set(style="whitegrid", palette="pastel")

st.set_page_config(page_title="Enhanced Finance Dashboard", layout="wide")
st.title("Enhanced Personal Finance Dashboard")

# Sidebar Inputs
st.sidebar.header("Configure Your Financial Data")

weekly_income = st.sidebar.number_input(
    "Weekly Income (₹)", min_value=0, value=5000, step=500
)
start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2025-09-01"))
num_weeks = st.sidebar.slider("Number of Weeks", min_value=1, max_value=52, value=12)

expense_categories = st.sidebar.multiselect(
    "Expense Categories",
    options=["Food", "Transport", "Shopping", "Misc"],
    default=["Food", "Transport", "Shopping", "Misc"],
)
expense_min = st.sidebar.number_input(
    "Min Expense per Category (₹)", min_value=0, value=400, step=50
)
expense_max = st.sidebar.number_input(
    "Max Expense per Category (₹)", min_value=expense_min, value=900, step=50
)

# Goal Tracking
st.sidebar.header("Savings Goal")
savings_goal = st.sidebar.number_input(
    "Set your savings goal (₹)", min_value=0, value=10000, step=500
)

# Prediction Horizon
prediction_days = st.sidebar.slider(
    "Days to predict into future", min_value=1, max_value=30, value=7
)

# Generate Date Range for weeks
weeks = pd.date_range(start=start_date, periods=num_weeks * 7)

# Build Finance DataFrame
columns = ["Date", "Category", "Description", "Amount", "Type"]
finance_df = pd.DataFrame(columns=columns)

# Add weekly income rows
for i, day in enumerate(weeks):
    if i % 7 == 0:
        finance_df = pd.concat(
            [
                finance_df,
                pd.DataFrame(
                    [[day, "Salary", f"Week {i//7+1} Salary", weekly_income, "Income"]],
                    columns=columns,
                ),
            ],
            ignore_index=True,
        )

np.random.seed(42)
# Generate expenses based on user input ranges and categories
for i, day in enumerate(weeks):
    week_num = i // 7 + 1
    if week_num == 2:  # Special condition as in original code
        expense = np.random.randint(expense_min + 200, expense_max + 700)
    else:
        expense = np.random.randint(expense_min, expense_max)
    if expense_categories:
        category = np.random.choice(expense_categories)
    else:
        category = "Misc"
    finance_df = pd.concat(
        [
            finance_df,
            pd.DataFrame(
                [[day, category, f"{category} expense", -expense, "Expense"]],
                columns=columns,
            ),
        ],
        ignore_index=True,
    )

finance_df["Date"] = pd.to_datetime(finance_df["Date"])
finance_df["Week"] = finance_df["Date"].dt.isocalendar().week

# Date Range Filter for display
min_date = finance_df["Date"].min().date()
max_date = finance_df["Date"].max().date()
start_filter, end_filter = st.sidebar.date_input(
    "Filter by Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date
)

if start_filter > end_filter:
    st.sidebar.error("Start date must be before end date.")
    st.stop()

finance_df_filtered = finance_df[
    (finance_df["Date"].dt.date >= start_filter)
    & (finance_df["Date"].dt.date <= end_filter)
].copy()

weekly_summary = (
    finance_df_filtered.groupby(["Week", "Type"])["Amount"].sum().unstack(fill_value=0)
)
weekly_summary["Expense"] = weekly_summary.get("Expense", 0).abs()

daily_exp = (
    finance_df_filtered[finance_df_filtered["Type"] == "Expense"]
    .groupby("Date")["Amount"]
    .sum()
    .abs()
    .reset_index()
)
if len(daily_exp) == 0:
    st.warning("No expense data in the selected date range.")
    st.stop()

daily_exp["Day_Num"] = (daily_exp["Date"] - daily_exp["Date"].min()).dt.days

X = daily_exp[["Day_Num"]]
y = daily_exp["Amount"]

rf_model = RandomForestRegressor(n_estimators=200, random_state=42)
rf_model.fit(X, y)

future_days = np.arange(X["Day_Num"].max() + 1, X["Day_Num"].max() + 1 + prediction_days).reshape(-1, 1)
future_pred = rf_model.predict(future_days)

# Income vs Expense Ratio
total_income = weekly_summary.get("Income", 0).sum()
total_expense = weekly_summary["Expense"].sum()
income_expense_ratio = total_income / total_expense if total_expense else np.inf
savings = total_income - total_expense
savings_percent = (savings / total_income) * 100 if total_income else 0

# Expense trend (7-day moving average)
daily_cum = finance_df_filtered.groupby(["Date", "Type"])["Amount"].sum().unstack(fill_value=0)
daily_cum["Expense"] = daily_cum.get("Expense", 0).abs()
daily_cum["Moving_Avg_Expense"] = daily_cum["Expense"].rolling(window=7, min_periods=1).mean()

# Comparison over periods
st.sidebar.header("Compare Two Periods")
comp1_start = st.sidebar.date_input("Period 1 Start", value=min_date, key="comp1_start")
comp1_end = st.sidebar.date_input("Period 1 End", value=min_date + pd.Timedelta(days=6), key="comp1_end")
comp2_start = st.sidebar.date_input("Period 2 Start", value=min_date + pd.Timedelta(days=7), key="comp2_start")
comp2_end = st.sidebar.date_input("Period 2 End", value=min_date + pd.Timedelta(days=13), key="comp2_end")

def get_summary_for_period(df, start, end):
    mask = (df["Date"].dt.date >= start) & (df["Date"].dt.date <= end)
    d = df.loc[mask]
    summary = d.groupby(["Type"])["Amount"].sum()
    summary["Expense"] = abs(summary.get("Expense", 0))
    summary["Income"] = summary.get("Income", 0)
    return summary

summary1 = get_summary_for_period(finance_df_filtered, comp1_start, comp1_end)
summary2 = get_summary_for_period(finance_df_filtered, comp2_start, comp2_end)

# Layout and Plots
col1, col2 = st.columns(2)

with col1:
    st.subheader("Weekly Income vs Expense")
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    ax1.bar(
        weekly_summary.index - 0.15,
        weekly_summary.get("Income", 0),
        width=0.3,
        label="Income",
        color="green",
    )
    ax1.bar(
        weekly_summary.index + 0.15,
        weekly_summary["Expense"],
        width=0.3,
        label="Expense",
        color="red",
    )
    week2_idx = weekly_summary.index[1] if len(weekly_summary.index) > 1 else weekly_summary.index[0]
    if (
        weekly_summary.loc[week2_idx, "Expense"]
        > weekly_summary.loc[week2_idx, "Income"]
    ):
        ax1.text(
            week2_idx,
            weekly_summary.loc[week2_idx, "Expense"] + 100,
            "🚨 Expense > Income",
            ha="center",
            color="red",
            fontweight="bold",
        )
    ax1.set_title("Weekly Income vs Expense", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Week Number")
    ax1.set_ylabel("Amount (₹)")
    ax1.legend()
    st.pyplot(fig1)

    st.subheader("Expenses by Category (Pie Chart)")
    if expense_categories:
        cat_exp = (
            finance_df_filtered[finance_df_filtered["Type"] == "Expense"]
            .groupby("Category")["Amount"]
            .sum()
            .abs()
        )
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        ax2.pie(
            cat_exp,
            labels=cat_exp.index,
            autopct="%1.1f%%",
            startangle=140,
            colors=sns.color_palette("pastel", len(cat_exp)),
        )
        ax2.axis("equal")
        ax2.set_title("Expense Breakdown by Category", fontsize=14, fontweight="bold")
        st.pyplot(fig2)
    else:
        st.info("No expense categories selected.")

    st.markdown("### Income vs Expense Ratio")
    st.write(
        f"Total Income: ₹{total_income:,.0f}  |  Total Expense: ₹{total_expense:,.0f}  |  "
        f"Ratio (Income / Expense): {income_expense_ratio:.2f}"
    )
    st.write(f"Savings: ₹{savings:,.0f} ({savings_percent:.2f} % of income)")
    goal_progress = min(max(savings / savings_goal, 0), 1) if savings_goal > 0 else 0
    st.progress(goal_progress)
    if savings >= savings_goal and savings_goal > 0:
        st.success("🎉 Congratulations! You have reached your savings goal!")
    elif savings_goal > 0:
        st.info(f"Keep going! You are {savings_goal - savings:,.0f}₹ away from your goal.")

with col2:
    st.subheader("Cumulative Income & Expense & Moving Avg Expense")
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    daily_cum["Cumulative_Expense"] = daily_cum["Expense"].cumsum()
    daily_cum["Cumulative_Income"] = daily_cum.get("Income", 0).cumsum()
    ax3.plot(
        daily_cum.index,
        daily_cum["Cumulative_Expense"],
        color="orange",
        linewidth=2.5,
        label="Cumulative Expense",
    )
    ax3.plot(
        daily_cum.index,
        daily_cum["Cumulative_Income"],
        color="green",
        linewidth=2.5,
        label="Cumulative Income",
    )
    ax3.plot(
        daily_cum.index,
        daily_cum["Moving_Avg_Expense"],
        color="blue",
        linestyle="--",
        linewidth=2.5,
        label="7-day Moving Avg Expense",
    )
    ax3.set_title("Cumulative & Trend of Income/Expense", fontsize=14, fontweight="bold")
    ax3.set_ylabel("Amount (₹)")
    ax3.legend()
    st.pyplot(fig3)

    st.subheader(f"Daily Expense Forecast (Next {prediction_days} Days)")
    fig4, ax4 = plt.subplots(figsize=(7, 5))
    ax4.scatter(X, y, color="blue", s=50, label="Actual Expenses", alpha=0.8)
    ax4.plot(
        future_days,
        future_pred,
        "r^",
        markersize=8,
        label="Predicted Expenses",
    )
    ax4.fill_between(
        future_days.ravel(),
        future_pred * 0.9,
        future_pred * 1.1,
        color="red",
        alpha=0.2,
        label="Prediction Range",
    )
    ax4.set_title("Daily Expense Forecast", fontsize=14, fontweight="bold")
    ax4.set_ylabel("Expenses (₹)")
    ax4.set_xlabel("Days since first record")
    ax4.legend()
    st.pyplot(fig4)

# Weekly Summary Table
st.markdown("### Weekly Summary Table")
st.dataframe(weekly_summary, use_container_width=True)

# Predicted Expenses and Download button
st.markdown(f"### Predicted Expenses for Next {prediction_days} Days")

predictions_df = pd.DataFrame(
    {"Day": [f"Day +{i}" for i in range(1, prediction_days + 1)],
     "Predicted Expense (₹)": [max(0, p) for p in future_pred]}
)

st.dataframe(predictions_df)

# CSV Download of predictions
csv_buffer = io.StringIO()
predictions_df.to_csv(csv_buffer, index=False)
st.download_button(
    label="Download Predictions CSV",
    data=csv_buffer.getvalue(),
    file_name="expense_predictions.csv",
    mime="text/csv",
)

# Comparison Over Periods Summary
st.markdown("### Comparison of Two Periods")
comp_df = pd.DataFrame({
    "Income": [summary1.get("Income", 0), summary2.get("Income", 0)],
    "Expense": [summary1.get("Expense", 0), summary2.get("Expense", 0)]
}, index=[f"{comp1_start} to {comp1_end}", f"{comp2_start} to {comp2_end}"])
st.dataframe(comp_df)

fig_comp, ax_comp = plt.subplots(figsize=(7, 4))
width = 0.35
ind = np.arange(len(comp_df))
ax_comp.bar(ind - width/2, comp_df["Income"], width, label="Income", color="green")
ax_comp.bar(ind + width/2, comp_df["Expense"], width, label="Expense", color="red")
ax_comp.set_xticks(ind)
ax_comp.set_xticklabels(comp_df.index, rotation=30)
ax_comp.set_title("Income vs Expense Comparison Between Periods")
ax_comp.legend()
st.pyplot(fig_comp)