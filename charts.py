import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets[tickets["resolution_hours"].notna()]
    means = (closed[closed["city"].isin(METROS)]
             .groupby("city")["resolution_hours"].mean().reindex(METROS))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(means.index, means.values)
    ax.set_ylim(bottom=0)                       # bars must start at zero
    ax.set_ylabel("Mean resolution time (hours)")
    slowest = means.idxmax()
    ax.set_title("%s is slowest: %.1f hours on average" % (slowest, means.max()))
    return fig


def chart_resolution_hist(tickets):
    hours = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(hours, bins=30)
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Tickets")
    ax.set_title("Median %.1f hours, but a long tail of slow tickets" % hours.median())
    return fig


def chart_corr_heatmap(features):
    num = features.select_dtypes(include=[np.number])
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    ax.set_title("Correlation of %d numeric features" % len(corr.columns))
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig
