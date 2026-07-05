
import pandas as pd
import os

RAW_PATH = "../datasets/"
OUTPUT_PATH = "../data/"

os.makedirs(OUTPUT_PATH, exist_ok=True)

users = pd.read_csv(RAW_PATH + "users.csv")
plans = pd.read_csv(RAW_PATH + "plans.csv")
subscriptions = pd.read_csv(RAW_PATH + "subscriptions.csv")
payments = pd.read_csv(RAW_PATH + "payments.csv")
usage = pd.read_csv(RAW_PATH + "usage_daily.csv")
campaigns = pd.read_csv(RAW_PATH + "campaign_touchpoints.csv")

users = users.drop_duplicates()
subscriptions = subscriptions.drop_duplicates()
payments = payments.drop_duplicates()
usage = usage.drop_duplicates()

users["signup_date"] = pd.to_datetime(users["signup_date"])
usage["date"] = pd.to_datetime(usage["date"])
payments["payment_date"] = pd.to_datetime(payments["payment_date"])

users["city_tier"] = users["city_tier"].fillna(2)
users["preferred_device"] = users["preferred_device"].fillna("unknown")

usage["minutes_used"] = usage["minutes_used"].fillna(0)
usage["sessions_count"] = usage["sessions_count"].fillna(0)
usage["feature_events"] = usage["feature_events"].fillna(0)

last_active = usage.groupby("user_id")["date"].max().reset_index()
last_active.columns = ["user_id","last_active_date"]

paid_months = payments.groupby("user_id").size().reset_index(name="lifetime_paid_months")

dim_users = users.merge(last_active,on="user_id",how="left")
dim_users = dim_users.merge(paid_months,on="user_id",how="left")

today = pd.to_datetime("today")
dim_users["tenure_days"] = (today - dim_users["signup_date"]).dt.days

avg_usage = usage.groupby("user_id")["minutes_used"].mean().reset_index()

def engagement(x):
    if x < 10:
        return "low"
    elif x < 30:
        return "medium"
    else:
        return "high"

avg_usage["engagement_band"] = avg_usage["minutes_used"].apply(engagement)

dim_users = dim_users.merge(avg_usage[["user_id","engagement_band"]],on="user_id",how="left")

dim_users.to_csv(OUTPUT_PATH + "dim_users_enriched.csv",index=False)

usage["week_start"] = usage["date"].dt.to_period("W").apply(lambda r: r.start_time)

weekly_usage = usage.groupby(["user_id","week_start"]).agg({
"minutes_used":"sum",
"sessions_count":"sum",
"feature_events":"sum",
"date":"nunique"
}).reset_index()

weekly_usage.columns=[
"user_id","week_start","total_minutes_week","sessions_week","feature_usage_count_week","active_days_week"
]

payments["week_start"] = payments["payment_date"].dt.to_period("W").apply(lambda r: r.start_time)

weekly_payments = payments.groupby(["user_id","week_start"]).agg({
"payment_id":"count",
"failure_reason":lambda x: x.notna().sum()
}).reset_index()

weekly_payments.columns=[
"user_id","week_start","payment_attempts_week","payment_failures_week"
]

fact_user_weekly = weekly_usage.merge(weekly_payments,on=["user_id","week_start"],how="left").fillna(0)
fact_user_weekly.to_csv(OUTPUT_PATH + "fact_user_weekly.csv",index=False)

subscriptions["status"] = subscriptions["status"].str.lower()
subscriptions["will_churn_14d"] = subscriptions["status"].apply(lambda x:1 if x=="cancelled" else 0)

recent_usage = fact_user_weekly.groupby("user_id").agg({
"active_days_week":"mean",
"total_minutes_week":"mean",
"sessions_week":"mean",
"payment_failures_week":"sum"
}).reset_index()

model_df = dim_users.merge(recent_usage,on="user_id",how="left")
model_df = model_df.merge(subscriptions[["user_id","will_churn_14d"]],on="user_id",how="left")

model_df["as_of_date"] = pd.to_datetime("today")

model_df.fillna(0).to_csv(OUTPUT_PATH + "model_churn_dataset.csv",index=False)

print("ETL pipeline completed")
