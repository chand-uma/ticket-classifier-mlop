"""Generate synthetic support tickets for local development.

Usage:
    python scripts/generate_synthetic.py --rows 1000 --out data/raw/tickets.csv
"""
import argparse
import random
from pathlib import Path

import pandas as pd

TEMPLATES = {
    "billing": [
        "I was charged twice for invoice #{n} this month, please refund the duplicate.",
        "My credit card was billed ${amt} but my plan should only cost ${amt2}.",
        "Why did my subscription price increase? I never agreed to a new rate.",
        "I need a copy of my invoice #{n} for expense reporting.",
        "The promo code I used at checkout was not applied to my bill.",
    ],
    "shipping": [
        "My order #{n} has not arrived after {d} weeks, where is it?",
        "Tracking for order #{n} says delivered but I never received the package.",
        "The package arrived damaged, the box was crushed during shipping.",
        "Can I change the delivery address for order #{n} before it ships?",
        "I was supposed to get express shipping but it's been {d} days already.",
    ],
    "account_access": [
        "I cannot log in to my account, the password reset email never arrives.",
        "My account was locked after too many login attempts, please unlock it.",
        "Two-factor authentication codes are not being sent to my phone.",
        "I think my account was hacked, there are logins I don't recognize.",
        "I changed my email address and now I can't access my account.",
    ],
    "product_defect": [
        "The device stopped working after {d} days, the screen won't turn on.",
        "The app crashes every time I try to open the settings page.",
        "Item #{n} arrived with a broken part and is unusable.",
        "The battery drains within an hour even when the product is idle.",
        "Firmware update bricked my unit, it just blinks a red light now.",
    ],
    "general_enquiry": [
        "What are your business hours for phone support?",
        "Do you ship internationally to Canada and the UK?",
        "Is there a student discount available for the annual plan?",
        "Where can I find documentation for the API integration?",
        "Can I upgrade my plan mid-cycle and how is it prorated?",
    ],
}


def make_row(rng: random.Random) -> dict:
    category = rng.choice(list(TEMPLATES))
    text = rng.choice(TEMPLATES[category]).format(
        n=rng.randint(10000, 99999),
        d=rng.randint(2, 14),
        amt=rng.randint(20, 200),
        amt2=rng.randint(5, 19),
    )
    # add some natural noise
    prefix = rng.choice(["", "Hi, ", "Hello team, ", "URGENT: ", "Hey - "])
    suffix = rng.choice(["", " Please help.", " Thanks.", " This is frustrating.", ""])
    return {"ticket_text": prefix + text + suffix, "category": category}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--out", type=str, default="data/raw/tickets.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    df = pd.DataFrame(make_row(rng) for _ in range(args.rows))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows -> {out}")
    print(df["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
