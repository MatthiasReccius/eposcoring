import pickle
from eposcoring.models.language_model import TransformersModel
from eposcoring.dimensions.dimensions_factory import build_dimensions
from config.dimensions import SEMANTIC_DIMENSIONS, EPO_DIMENSIONS

def main():
    language_model = TransformersModel()
    dimensions = build_dimensions(
        language_model,
        semantic_config=SEMANTIC_DIMENSIONS,
        epo_config=EPO_DIMENSIONS,
    )
    with open("data/outputs/dimensions.pkl", "wb") as f:
        pickle.dump(dimensions, f)

if __name__ == "__main__":
    main()