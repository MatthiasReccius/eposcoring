# scripts/run_scoring.py

import argparse
import pickle
from eposcoring.scoring.epo_scorer import EPOScorer_sentences
from eposcoring.utils.kaggle_io import download_dataset, upload_dataset

def parse_args():
    parser = argparse.ArgumentParser(description="Score documents using a precomputed EPO dimension.")
    parser.add_argument("--docs", required=True, help="Path to sentencized docs pickle")
    parser.add_argument("--dimensions", required=True, help="Path to precomputed dimensions pickle")
    parser.add_argument("--dimension_name", required=True, help="Name of the dimension to score with")
    parser.add_argument("--output", required=True, help="Path to output scores CSV")
    parser.add_argument("--embeddings_file", required=False, help="Filename for embeddings hdf5 output")
    parser.add_argument("--sentence_level", action="store_true", help="Enable sentence level scoring")
    parser.add_argument("--threshold", type=float, default=0.5, help="GPU cache cleaning threshold")
    parser.add_argument("--upload", action="store_true", help="Upload output to Kaggle after scoring")
    parser.add_argument("--kaggle_dataset", required=False, help="Kaggle dataset name to upload to")
    parser.add_argument("--kaggle_docs_dataset", required=False, help="Kaggle dataset to download docs from")
    return parser.parse_args()

def main():
    args = parse_args()

    if args.kaggle_docs_dataset:
        print(f"Downloading docs from Kaggle dataset {args.kaggle_docs_dataset}...")
        download_dataset(args.kaggle_docs_dataset, "data/intermediate")

    print(f"Loading docs from {args.docs}...")
    with open(args.docs, "rb") as f:
        docs = pickle.load(f)

    print(f"Loading dimensions from {args.dimensions}...")
    with open(args.dimensions, "rb") as f:
        dimensions = pickle.load(f)

    if args.dimension_name not in dimensions:
        raise KeyError(f"Dimension '{args.dimension_name}' not found in {args.dimensions}. "
                       f"Available dimensions: {list(dimensions.keys())}")

    print(f"Scoring with dimension '{args.dimension_name}'...")
    scorer = EPOScorer_sentences(
        semantic_dimension=dimensions[args.dimension_name],
        docs=docs,
        path=args.output,
        sentence_level_scoring=args.sentence_level,
        embeddings_to_file_name=args.embeddings_file,
        threshold=args.threshold,
    )
    scorer()

    if args.upload:
        print(f"Uploading {args.output} to Kaggle dataset {args.kaggle_dataset}...")
        upload_dataset(args.output, args.kaggle_dataset)

    print("Scoring complete.")

if __name__ == "__main__":
    main()