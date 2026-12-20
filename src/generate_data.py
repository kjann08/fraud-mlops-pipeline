"""Write simulated transactions to a CSV file: python -m src.generate_data"""
import argparse
from pathlib import Path

from src.data import generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--out", default="data/transactions.csv")
    args = parser.parse_args()

    df = generate(args.rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out} (fraud rate {df['is_fraud'].mean():.2%})")


if __name__ == "__main__":
    main()
