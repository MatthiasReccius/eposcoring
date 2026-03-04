# scripts/run_dimensions.py

import argparse
import pickle
from eposcoring.models.language_model import TransformersModel
from eposcoring.dimensions.dimensions_factory import build_dimensions
from config.dimensions import SEMANTIC_DIMENSIONS, EPO_DIMENSIONS
from eposcoring.utils.kaggle_io import upload_dataset

def parse_args():
    parser = argparse.ArgumentParser(description="Build and compute semantic and EPO dimensions.")
    parser.add_argument("--model_path", required=False,
                        default="mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis",
                        help="HuggingFace model path")
    parser.add_argument("--output", required=True, help="Path to save computed dimensions as pickle")
    parser.add_argument("--semantic_only", action="store_true", help="Build only semantic dimensions")
    parser.add_argument("--upload", action="store_true", help="Upload output to Kaggle after processing")
    parser.add_argument("--kaggle_dataset", required=False, help="Kaggle dataset name to upload to")
    return parser.parse_args()

def main():
    args = parse_args()

    print(f"Loading language model from {args.model_path}...")
    language_model = TransformersModel(model_path=args.model_path)

    print("Building dimensions...")
    dimensions = build_dimensions(
        language_model,
        semantic_config=SEMANTIC_DIMENSIONS,
        epo_config=None if args.semantic_only else EPO_DIMENSIONS,
    )

    print(f"Saving dimensions to {args.output}...")
    with open(args.output, "wb") as f:
        pickle.dump(dimensions, f)

    if args.upload:
        print(f"Uploading {args.output} to Kaggle dataset {args.kaggle_dataset}...")
        upload_dataset(args.output, args.kaggle_dataset)

    print("Dimensions built successfully.")

if __name__ == "__main__":
    main()