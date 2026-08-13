"""
Generate a simple production architecture diagram for Talknlock.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUTPUT_PATH = Path(__file__).resolve().parent / "Architecture_Diagram.png"

steps = [
    (
        "Data Sources",
        "Meta Ads, TikTok, LinkedIn, Google Analytics, CRM, Sheets, Client Feedback",
    ),
    (
        "Data Ingestion",
        "API connectors, scheduled jobs, webhook events, file uploads",
    ),
    (
        "Data Storage",
        "PostgreSQL for structured data, object storage for raw exports and reports",
    ),
    (
        "Feature Processing",
        "Cleaning, aggregation, client-level windows, feature store",
    ),
    (
        "ML Layer",
        "Churn model, content performance model, lead scoring model",
    ),
    (
        "LLM / AI Reasoning Layer",
        "Summaries, recommendations, client-friendly reports, human approval",
    ),
    (
        "API / Backend",
        "FastAPI, authentication, role-based access, prediction endpoints",
    ),
    (
        "Dashboard / App",
        "Streamlit or React dashboard for account managers and leadership",
    ),
    (
        "Monitoring & Retraining",
        "Drift monitoring, logging, alerts, scheduled retraining, audit trail",
    ),
]

fig, ax = plt.subplots(figsize=(10, 14))

ax.set_xlim(0, 1)
ax.set_ylim(0, len(steps) + 1)
ax.axis("off")

y_positions = []

for i, (title, description) in enumerate(steps):
    y = len(steps) - i
    y_positions.append(y)

    box = FancyBboxPatch(
        (0.12, y),
        0.76,
        0.78,
        boxstyle="round,pad=0.02",
        facecolor="#EAF3FB",
        edgecolor="#1F6FB2",
        linewidth=1.5,
    )

    ax.add_patch(box)

    ax.text(
        0.5,
        y + 0.55,
        title,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
    )

    ax.text(
        0.5,
        y + 0.25,
        description,
        ha="center",
        va="center",
        fontsize=8.5,
        color="#222222",
        wrap=True,
    )

    if i > 0:
        ax.annotate(
            "",
            xy=(0.5, y + 0.78),
            xytext=(0.5, y_positions[i - 1]),
            arrowprops=dict(
                arrowstyle="->",
                color="#1F6FB2",
                lw=2,
            ),
        )

ax.text(
    0.98,
    len(steps) / 2 + 0.5,
    "Security / Privacy / RBAC / Audit Logs / PII Masking",
    rotation=90,
    va="center",
    ha="right",
    fontsize=9,
    color="#444444",
)

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")

print(f"Architecture diagram saved to: {OUTPUT_PATH}")
