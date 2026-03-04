import pickle
from eposcoring.preprocessing.documents import prepare_documents

def main():
    docs = prepare_documents(
        path_to_csv="data/raw/my_data.csv",
        doc_column_name="body_presentation",
        id_column_name="an",
        sentence_sep=True,
    )
    with open("data/intermediate/docs_sentencized.pkl", "wb") as f:
        pickle.dump(docs, f)

if __name__ == "__main__":
    main()