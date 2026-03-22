import argparse
import os

import pandas as pd


def load_csv_files(file_paths):
    frames = []
    for path in file_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"CSV file not found: {path}")
        frames.append(pd.read_csv(path))
        print(f"Loaded {path}: {len(frames[-1])} rows")
    return pd.concat(frames, ignore_index=True)


def balance_data(df, label_column):
    counts = df[label_column].value_counts()
    max_count = counts.max()

    if max_count / counts.min() < 1.5:
        print("Data is already balanced. Skipping oversampling.")
        return df

    print("Balancing data by oversampling minority classes...")
    frames = [df]
    for cls, cnt in counts.items():
        if cnt < max_count:
            needed = max_count - cnt
            frames.append(df[df[label_column] == cls].sample(needed, replace=True, random_state=42))

    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Combine CSV dataset files and optionally perform balancing")
    parser.add_argument("--inputs", nargs="+", required=True, help="Input dataset CSV files")
    parser.add_argument("--output", default="dataset_cleaned.csv", help="Output CSV file")
    parser.add_argument("--label-column", default=None, help="Label column name (default: last column)")
    parser.add_argument("--balance", action="store_true", help="Perform simple oversampling for class balance")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle rows after processing")
    args = parser.parse_args()

    df = load_csv_files(args.inputs)

    if args.label_column is None:
        args.label_column = df.columns[-1]

    if args.label_column not in df.columns:
        raise ValueError(f"Label column not found: {args.label_column}")

    print(f"Using label column: {args.label_column}")

    if args.balance:
        df = balance_data(df, args.label_column)

    df = df.drop_duplicates().reset_index(drop=True)
    if args.shuffle:
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"Final dataset rows: {len(df)}")
    df.to_csv(args.output, index=False)
    print(f"Saved cleaned dataset to {args.output}")


if __name__ == "__main__":
    main()
