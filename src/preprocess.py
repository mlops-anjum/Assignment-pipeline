import os
import pandas as pd

def main():
    raw_path = "project/data/raw/dataset.csv"
    out_path = "project/data/processed/clean_data.csv"

    df = pd.read_csv(raw_path)
    df = df.dropna()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Preprocessed data saved to {out_path} with shape {df.shape}")

if __name__ == "__main__":
    main()
