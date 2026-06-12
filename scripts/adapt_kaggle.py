
import pandas as pd

df = pd.read_csv("data/raw/kaggle_raw.csv")

# This dataset's 5 Ticket Type values -> your pipeline's categories
category_map = {
    "Technical issue": "product_defect",
    "Billing inquiry": "billing",
    "Refund request": "billing",
    "Cancellation request": "account_access",
    "Product inquiry": "general_enquiry",
}

text = (
    df["Ticket Subject"].fillna("") + ". " + df["Ticket Description"].fillna("")
).str.replace(r"\{product_purchased\}", "product", regex=True).str.strip()

out = pd.DataFrame({
    "ticket_text": text,
    "category": df["Ticket Type"].map(category_map),
}).dropna(subset=["category"])

out = out[out["ticket_text"].str.len() >= 10]
out.to_csv("data/raw/tickets.csv", index=False)

print(f"Wrote {len(out)} rows -> data/raw/tickets.csv")
print(out["category"].value_counts())