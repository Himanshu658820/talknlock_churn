"""
Generate synthetic marketing/client dataset for Talknlock.

This creates 500 records:
- 100 clients
- 5 monthly records per client

Each record contains marketing performance metrics and a churn label.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CLIENTS = 100
MONTHS_PER_CLIENT = 5

DATA_PATH = Path(__file__).resolve().parent / "agency_churn_data.csv"

INDUSTRIES = [
    "Fashion",
    "Education",
    "SaaS",
    "Real Estate",
    "Healthcare",
    "Food",
    "Fitness",
    "Finance",
]

PLATFORMS = ["Instagram", "LinkedIn", "YouTube", "Facebook", "TikTok"]
PLATFORM_PROBS = [0.35, 0.15, 0.15, 0.20, 0.15]

CONTENT_TYPES = ["Reel", "Carousel", "Static Image", "Story", "Video", "Blog"]
CONTENT_TYPE_PROBS = [0.30, 0.20, 0.15, 0.15, 0.15, 0.05]

TOPICS = [
    "Product Education",
    "Behind The Scenes",
    "Testimonial",
    "Offer",
    "Trend",
    "How-to",
    "FAQ",
]

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

POSTING_HOURS = [7, 9, 12, 15, 18, 20, 22]
HOUR_PROBS = [0.10, 0.12, 0.18, 0.12, 0.20, 0.18, 0.10]

PLATFORM_FACTOR = {
    "Instagram": 1.30,
    "TikTok": 1.40,
    "YouTube": 1.10,
    "Facebook": 1.00,
    "LinkedIn": 0.90,
}

CONTENT_FACTOR = {
    "Reel": 1.60,
    "Video": 1.40,
    "Carousel": 1.20,
    "Story": 1.10,
    "Static Image": 1.00,
    "Blog": 0.80,
}

TOPIC_FACTOR = {
    "Product Education": 1.30,
    "How-to": 1.25,
    "Trend": 1.20,
    "Testimonial": 1.10,
    "Offer": 1.00,
    "Behind The Scenes": 0.95,
    "FAQ": 0.90,
}

INDUSTRY_REVENUE_FACTOR = {
    "Finance": 1.50,
    "SaaS": 1.40,
    "Real Estate": 1.30,
    "Healthcare": 1.20,
    "Education": 1.10,
    "Fashion": 1.00,
    "Fitness": 0.95,
    "Food": 0.90,
}


def sigmoid(x):
    """
    Stable sigmoid for a single numeric value.
    """
    x = float(x)
    x = float(np.clip(x, -20.0, 20.0))
    return float(1.0 / (1.0 + np.exp(-x)))


def generate_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    records = []

    for client_number in range(1, N_CLIENTS + 1):
        client_id = f"C{client_number:03d}"
        industry = str(rng.choice(INDUSTRIES))
        tenure_months = int(rng.integers(2, 36))

        base_satisfaction = float(np.clip(rng.normal(7.0, 1.5), 1.0, 10.0))
        base_report_delay = float(np.clip(rng.gamma(2.0, 2.0), 0.0, 15.0))
        base_support_tickets = int(rng.poisson(2.0))

        industry_revenue_factor = INDUSTRY_REVENUE_FACTOR[industry]

        for month in range(1, MONTHS_PER_CLIENT + 1):
            platform = str(rng.choice(PLATFORMS, p=PLATFORM_PROBS))
            content_type = str(rng.choice(CONTENT_TYPES, p=CONTENT_TYPE_PROBS))
            topic = str(rng.choice(TOPICS))
            posting_day = str(rng.choice(DAYS))
            posting_hour = int(rng.choice(POSTING_HOURS, p=HOUR_PROBS))

            ad_spend = round(float(np.exp(rng.normal(6.0, 0.75))), 2)

            platform_factor = PLATFORM_FACTOR[platform]
            content_factor = CONTENT_FACTOR[content_type]
            topic_factor = TOPIC_FACTOR[topic]

            reach = max(
                150.0,
                ad_spend
                * platform_factor
                * content_factor
                * float(rng.uniform(12.0, 35.0)),
            )
            reach = round(reach, 0)

            impressions = round(reach * float(rng.uniform(1.2, 1.9)), 0)

            engagement_base = (
                0.018 * content_factor * topic_factor * float(rng.normal(1.0, 0.25))
                + max(0.0, base_satisfaction - 6.0) * 0.001
            )
            engagement_base = float(np.clip(engagement_base, 0.001, 0.12))

            likes = int(
                max(
                    0,
                    round(
                        impressions * engagement_base * float(rng.uniform(0.65, 0.95))
                    ),
                )
            )
            comments = int(max(0, round(likes * float(rng.uniform(0.02, 0.09)))))
            shares = int(max(0, round(likes * float(rng.uniform(0.01, 0.06)))))
            saves = int(max(0, round(likes * float(rng.uniform(0.05, 0.18)))))

            if content_type in ["Reel", "Video"]:
                video_views = int(
                    round(impressions * float(rng.uniform(0.35, 0.85)), 0)
                )
            else:
                video_views = 0

            watch_time = int(round(video_views * float(rng.uniform(8.0, 35.0)), 0))

            click_rate = max(
                0.0002, 0.004 * topic_factor * float(rng.normal(1.0, 0.35))
            )
            clicks = max(0.0, impressions * click_rate)

            leads = int(clicks * float(rng.uniform(0.04, 0.22)))
            revenue = round(
                leads * float(rng.uniform(80.0, 650.0)) * industry_revenue_factor, 2
            )

            engagement_rate = round(
                (
                    (likes + 4 * comments + 3 * shares + 2 * saves)
                    / max(impressions, 1.0)
                )
                * 100.0,
                3,
            )

            click_rate_pct = clicks / max(impressions, 1.0) * 100.0

            performance_score = (
                engagement_rate * 8.0
                + click_rate_pct * 6.0
                + min(leads, 100) * 0.5
                + float(rng.normal(0.0, 4.0))
            )
            performance_score = round(float(np.clip(performance_score, 0.0, 100.0)), 2)

            satisfaction_score = float(
                np.clip(
                    base_satisfaction
                    + (performance_score - 50.0) * 0.02
                    + rng.normal(0.0, 0.6),
                    1.0,
                    10.0,
                )
            )
            satisfaction_score = round(satisfaction_score, 2)

            report_delay_days = round(
                float(max(0.0, base_report_delay + rng.normal(0.0, 1.5))), 1
            )
            support_tickets = int(max(0, base_support_tickets + rng.poisson(1.0)))

            roi = round((revenue - ad_spend) / max(ad_spend, 1.0), 3)

            churn_logit = (
                -1.4
                + 1.7 * float(satisfaction_score < 6.0)
                + 0.9 * float(report_delay_days > 5.0)
                + 0.6 * float(support_tickets > 3)
                - 1.1 * float(roi > 1.0)
                - 0.7 * float(engagement_rate > 2.0)
                + 0.4 * float(ad_spend > 800.0)
                + float(rng.normal(0.0, 0.35))
            )

            churn_probability = sigmoid(churn_logit)
            churn = int(rng.random() < churn_probability)

            records.append(
                {
                    "client_id": client_id,
                    "month": month,
                    "industry": industry,
                    "platform": platform,
                    "content_type": content_type,
                    "content_topic": topic,
                    "posting_day": posting_day,
                    "posting_hour": posting_hour,
                    "ad_spend": ad_spend,
                    "reach": reach,
                    "impressions": impressions,
                    "likes": likes,
                    "comments": comments,
                    "shares": shares,
                    "saves": saves,
                    "video_views": video_views,
                    "watch_time": watch_time,
                    "clicks": round(clicks, 0),
                    "leads": leads,
                    "revenue": revenue,
                    "engagement_rate": engagement_rate,
                    "performance_score": performance_score,
                    "satisfaction_score": satisfaction_score,
                    "report_delay_days": report_delay_days,
                    "support_tickets": support_tickets,
                    "tenure_months": tenure_months,
                    "roi": roi,
                    "churn": churn,
                }
            )

    df = pd.DataFrame(records)
    df.insert(0, "record_id", [f"R{i+1:04d}" for i in range(len(df))])
    return df


if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv(DATA_PATH, index=False)

    print(f"Dataset saved to: {DATA_PATH}")
    print(f"Shape: {df.shape}")
    print(f"Churn rate: {df['churn'].mean():.2%}")
