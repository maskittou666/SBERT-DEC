import config
import preprocessing
import utils
import numpy as np
import os
import pickle
from sentence_transformers import SentenceTransformer

if __name__ == "__main__":

    args = config.get_args()

    # Make directory
    utils.make_directory_doc(args)

    # Load dataset
    abstract, label = preprocessing.load_dataset(args)

    # Apply stemming
    abstract = preprocessing.stemming(abstract)

    # Load SBERT model and generate embeddings
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    embedding_vector = sbert_model.encode(abstract, convert_to_numpy=True)

    # Save embeddings
    save_path = os.path.join(args.save_embedding_vector, args.dataset)
    with open(save_path, "wb") as f:
        pickle.dump([embedding_vector, label], f)
    
    print(f"SBERT embeddings saved at {save_path}")
