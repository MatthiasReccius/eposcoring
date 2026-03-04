import pickle
from eposcoring.scoring.epo_scorer import EPOScorer_sentences

def main():
    with open("data/intermediate/docs_sentencized.pkl", "rb") as f:
        docs = pickle.load(f)
    with open("data/outputs/dimensions.pkl", "rb") as f:
        dimensions = pickle.load(f)

    scorer = EPOScorer_sentences(
        semantic_dimension=dimensions["epo_dim_agency"],
        docs=docs,
        path="data/outputs/scores_agency.csv",
        sentence_level_scoring=True,
        embeddings_to_file_name="embeddings_agency.hdf5",
        threshold=0.5,
    )
    scorer()

if __name__ == "__main__":
    main()