import pandas as pd

from mlops.flows.data_pipeline import clean, clean_text, split


def make_df(n=200):
    rows = []
    cats = ["billing", "shipping", "account_access", "product_defect", "general_enquiry"]
    for i in range(n):
        rows.append({"ticket_text": f"This is sample ticket number {i} about an issue", "category": cats[i % 5]})
    return pd.DataFrame(rows)


def test_clean_text_normalizes():
    assert clean_text("  HELLO!! Order #123 http://x.com  ") == "hello order #123"


def test_clean_drops_bad_rows():
    df = make_df(50)
    df.loc[0, "ticket_text"] = None
    df.loc[1, "category"] = "not_a_category"
    df.loc[2, "ticket_text"] = "short"
    cleaned = clean.fn(df) if hasattr(clean, "fn") else clean(df)
    assert len(cleaned) == 47
    assert cleaned["category"].isin(
        {"billing", "shipping", "account_access", "product_defect", "general_enquiry"}
    ).all()


def test_split_ratios():
    df = make_df(200)
    fn = split.fn if hasattr(split, "fn") else split
    train, val, test = fn(df)
    assert len(train) == 140
    assert abs(len(val) - 30) <= 2
    assert len(train) + len(val) + len(test) == 200
