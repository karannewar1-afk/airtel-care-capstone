import json
import os

import numpy as np
import pandas as pd

os.makedirs("outputs", exist_ok=True)

tickets = pd.read_csv("data/clean/tickets.csv")
closed = tickets[tickets["resolution_hours"].notna()].copy()
hours = closed["resolution_hours"]


# ---------- Task 1: descriptives and outliers ----------
q1 = hours.quantile(0.25)
q3 = hours.quantile(0.75)
iqr = q3 - q1

descriptives = [
    ("n", len(hours)),
    ("mean", hours.mean()),
    ("median", hours.median()),
    ("std_sample", hours.std(ddof=1)),
    ("std_population", hours.std(ddof=0)),
    ("skew", hours.skew()),
    ("q1", q1),
    ("q3", q3),
]
pd.DataFrame(descriptives, columns=["metric", "value"]).round(2).to_csv(
    "outputs/descriptives.csv", index=False)

z = (hours - hours.mean()) / hours.std(ddof=0)
outliers = [
    ("IQR", 1.0, int((hours > q3 + 1.0 * iqr).sum())),
    ("IQR", 1.5, int((hours > q3 + 1.5 * iqr).sum())),
    ("IQR", 3.0, int((hours > q3 + 3.0 * iqr).sum())),
    ("z-score", 3, int((z.abs() > 3).sum())),
]
pd.DataFrame(outliers, columns=["method", "parameter", "count"]).to_csv(
    "outputs/outliers.csv", index=False)


# ---------- Task 2: sampling and the central limit theorem ----------
pop_mean = hours.mean()
pop_share = closed["city"].value_counts(normalize=True)


def city_tvd(sample):
    share = sample["city"].value_counts(normalize=True).reindex(pop_share.index, fill_value=0)
    return 0.5 * float((share - pop_share).abs().sum())


srs = closed.sample(400, random_state=7)
stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
convenience = closed.sort_values(["city", "ticket_id"]).head(400)

sampling = []
for method, s in [("srs", srs), ("stratified", stratified), ("convenience", convenience)]:
    sampling.append((method, len(s),
                     round(abs(s["resolution_hours"].mean() - pop_mean), 2),
                     round(city_tvd(s), 3)))
pd.DataFrame(sampling, columns=["method", "n", "mean_error", "city_tvd"]).to_csv(
    "outputs/sampling.csv", index=False)

rng = np.random.default_rng(42)
values = hours.values
means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
sd_means = float(means.std(ddof=1))
theoretical_se = float(hours.std(ddof=0) / np.sqrt(50))
clt = {
    "empirical_sd_of_means": round(sd_means, 3),
    "theoretical_se": round(theoretical_se, 3),
    "ratio": round(sd_means / theoretical_se, 3),
    "skew_of_means": round(float(pd.Series(means).skew()), 3),
    "skew_of_population": round(float(hours.skew()), 3),
}
with open("outputs/clt.json", "w") as f:
    json.dump(clt, f, indent=2)

for name in ["descriptives", "outliers", "sampling"]:
    print(pd.read_csv("outputs/%s.csv" % name))
print(clt)


# ---------- Task 3: hypothesis tests ----------
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
tests = []


def decide(p):
    return "reject_H0" if p < 0.05 else "fail_to_reject_H0"


# T1: one-sample, H0 mean = 24
n = len(hours)
t1 = (hours.mean() - 24) / (hours.std(ddof=1) / np.sqrt(n))
p1 = 2 * stats.t.sf(abs(t1), n - 1)
tests.append(("T1", "one-sample: mean resolution time is 24 hours", t1, n - 1, p1, decide(p1)))

# T2: weekday against weekend (Welch standard error, df = n1 + n2 - 2)
day = pd.to_datetime(closed["created_at"]).dt.dayofweek
wk = hours[day < 5]
we = hours[day >= 5]
t2 = (wk.mean() - we.mean()) / np.sqrt(wk.var(ddof=1) / len(wk) + we.var(ddof=1) / len(we))
df2 = len(wk) + len(we) - 2
p2 = 2 * stats.t.sf(abs(t2), df2)
tests.append(("T2", "two-sample: weekday vs weekend mean resolution time", t2, df2, p2, decide(p2)))

# T3: paired, hours_before - hours_after for the 30 agents
agents = pd.read_csv("data/agents.csv")
d = (agents["hours_before"] - agents["hours_after"]).values
t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
p3 = 2 * stats.t.sf(abs(t3), len(d) - 1)
tests.append(("T3", "paired: mean difference before - after is 0", t3, len(d) - 1, p3, decide(p3)))

# T4: one-way ANOVA across the four metro cities
metro = closed[closed["city"].isin(METROS)]
groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS]
f4, p4 = stats.f_oneway(*groups)
tests.append(("T4", "ANOVA: equal mean resolution time in four metro cities", f4, len(METROS) - 1, p4, decide(p4)))

# T5: chi-square of city against channel
table = pd.crosstab(metro["city"], metro["channel"])
chi, p5, dof5, _ = stats.chi2_contingency(table)
tests.append(("T5", "chi-square: channel mix does not depend on city", chi, dof5, p5, decide(p5)))

pd.DataFrame(tests, columns=["test_id", "description", "statistic", "df", "p_value", "decision"]).to_csv(
    "outputs/hypothesis_tests.csv", index=False)


# ---------- Task 4a: 95% confidence intervals per metro city ----------
ci_rows = []
for c, g in zip(METROS, groups):
    m, s, k = g.mean(), g.std(ddof=1), len(g)
    half = stats.t.ppf(0.975, k - 1) * s / np.sqrt(k)
    ci_rows.append((c, k, round(m, 2), round(m - half, 2), round(m + half, 2)))
pd.DataFrame(ci_rows, columns=["city", "n", "mean", "ci_low", "ci_high"]).to_csv(
    "outputs/confidence_intervals.csv", index=False)


# ---------- Task 4b: simulated error rates ----------
err_rows = []
for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
    rng = np.random.default_rng(11)               # fresh generator for each scenario
    pop = hours.values - hours.mean() + true_mean
    crit = stats.t.ppf(0.975, size - 1)
    rejects = 0
    for _ in range(2000):
        sample = rng.choice(pop, size=size, replace=True)
        t = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(size))
        if abs(t) > crit:
            rejects += 1
    err_rows.append((true_mean, size, rejects / 2000))
pd.DataFrame(err_rows, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
    "outputs/error_rates.csv", index=False)

pd.set_option("display.width", 200)
for name in ["hypothesis_tests", "confidence_intervals", "error_rates"]:
    print(pd.read_csv("outputs/%s.csv" % name))
