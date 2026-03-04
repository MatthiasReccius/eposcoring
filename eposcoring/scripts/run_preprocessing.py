# scripts/run_preprocessing.py

import argparse
import pickle
from eposcoring.preprocessing.documents import prepare_documents
from eposcoring.utils.kaggle_io import upload_dataset

def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess documents from CSV to sentencized pickle.")
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--doc_column", required=True, help="Name of the document column in the CSV")
    parser.add_argument("--id_column", required=True, help="Name of the ID column in the CSV")
    parser.add_argument("--output", required=True, help="Path to output pickle file")
    parser.add_argument("--upload", action="store_true", help="Upload output to Kaggle after processing")
    parser.add_argument("--kaggle_dataset", required=False, help="Kaggle dataset name to upload to")
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"Preprocessing {args.input}...")
    docs = prepare_documents(
        path_to_csv=args.input,
        doc_column_name=args.doc_column,
        id_column_name=args.id_column,
        sentence_sep=True,
    )

    print(f"Saving sentencized docs to {args.output}...")
    with open(args.output, "wb") as f:
        pickle.dump(docs, f)

    if args.upload:
        print(f"Uploading {args.output} to Kaggle dataset {args.kaggle_dataset}...")
        upload_dataset(args.output, args.kaggle_dataset)

    print("Preprocessing complete.")

if __name__ == "__main__":
    main()