from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "transactions.csv"


def build_customer_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Build RFM features (recency, frequency, monetary) per customer."""
    required = {"customer_id", "purchase_date", "amount"}
    missing = required - set(transactions.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    tx = transactions.copy()
    tx["purchase_date"] = pd.to_datetime(tx["purchase_date"], errors="coerce")
    tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce")
    tx = tx.dropna(subset=["customer_id", "purchase_date", "amount"])
    if tx.empty:
        raise ValueError("No valid transaction rows found in the dataset.")

    reference_date = tx["purchase_date"].max() + pd.Timedelta(days=1)
    rfm = tx.groupby("customer_id").agg(
        last_purchase=("purchase_date", "max"),
        frequency=("purchase_date", "count"),
        monetary=("amount", "sum"),
    )
    rfm["recency"] = (reference_date - rfm["last_purchase"]).dt.days
    return rfm[["recency", "frequency", "monetary"]].reset_index()


def segment_customers(rfm: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    """Scale RFM values, cluster customers, and assign readable segment labels."""
    required = {"customer_id", "recency", "frequency", "monetary"}
    missing = required - set(rfm.columns)
    if missing:
        raise ValueError(f"RFM data is missing columns: {', '.join(sorted(missing))}")

    result = rfm.copy()
    if len(result) == 0:
        raise ValueError("No customers available for segmentation.")

    actual_clusters = max(1, min(int(n_clusters), len(result)))
    features = result[["recency", "frequency", "monetary"]].astype(float)
    scaled = StandardScaler().fit_transform(features)

    if actual_clusters == 1:
        result["cluster"] = 0
    else:
        model = KMeans(n_clusters=actual_clusters, random_state=42, n_init=10)
        result["cluster"] = model.fit_predict(scaled)

    stats = result.groupby("cluster").agg(
        avg_monetary=("monetary", "mean"),
        avg_frequency=("frequency", "mean"),
    )
    # Rank by spend first, then purchase frequency.
    ranked = stats.sort_values(["avg_monetary", "avg_frequency"], ascending=False)
    labels = ["Champions", "Loyal Customers", "Potential Customers", "At Risk"]
    label_map = {
        cluster: labels[min(rank, len(labels) - 1)]
        for rank, cluster in enumerate(ranked.index)
    }
    result["segment"] = result["cluster"].map(label_map)
    return result


def recommend_products(
    transactions: pd.DataFrame, customer_id, top_n: int = 5
) -> pd.DataFrame:
    """Recommend popular products the customer has not purchased before."""
    required = {"customer_id", "product_id"}
    missing = required - set(transactions.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    tx = transactions.copy()
    if "product_name" not in tx.columns:
        tx["product_name"] = tx["product_id"].astype(str)

    purchased = set(
        tx.loc[tx["customer_id"].astype(str) == str(customer_id), "product_id"].astype(str)
    )
    popularity = (
        tx.assign(product_id=tx["product_id"].astype(str))
        .groupby(["product_id", "product_name"], as_index=False)
        .agg(popularity=("customer_id", "count"))
        .sort_values(["popularity", "product_name"], ascending=[False, True])
    )
    recommendations = popularity[~popularity["product_id"].isin(purchased)].head(max(1, int(top_n)))
    if recommendations.empty:
        return pd.DataFrame(columns=["product_id", "product_name", "popularity"])
    return recommendations.reset_index(drop=True)


def load_transactions(path: Path = DEFAULT_DATA) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Ensure data/transactions.csv is included."
        )
    return pd.read_csv(path)


if __name__ == "__main__":
    transactions = load_transactions()
    rfm = build_customer_features(transactions)
    segmented = segment_customers(rfm)
    output_dir = ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    segmented.to_csv(output_dir / "customer_segments.csv", index=False)
    print(f"Analysis complete. Saved {len(segmented)} customer segments to {output_dir}.")
