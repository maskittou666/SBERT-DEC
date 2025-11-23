
from dec import DeepEmbeddingClustering
import numpy as np
import pickle
import config
import utils
import os
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score, fowlkes_mallows_score
from sklearn.manifold import TSNE  # Replace PCA with TSNE

if __name__ == "__main__":
    args = config.get_args()

    # Load SBERT embeddings
    data_path = os.path.join(args.save_embedding_vector, args.dataset)

    if os.path.isfile(data_path):
        with open(data_path, "rb") as f:
            embedding_vector, label = pickle.load(f)

        # Normalize embeddings
        normalized_doc_embeddings = utils.normalization_vector(embedding_vector)

        # Check clustering accuracy with K-Means
        utils.check_kmean_accuracy(normalized_doc_embeddings, label)

        # Initialize DEC model
        dec = DeepEmbeddingClustering(args, n_clusters=len(np.unique(label)))

        # Pretrain autoencoder with updated iters
        dec.initialize(args, normalized_doc_embeddings,
                       finetune_iters=20,
                       layerwise_pretrain_iters=20)

        # Train DEC model
        y_pred = dec.cluster(args, x_data=normalized_doc_embeddings, y_data=label, test=args.task)

        import umap
        import seaborn as sns
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
        from sklearn.metrics import adjusted_rand_score, fowlkes_mallows_score

        print("\nVisualizing clustering results with t-SNE and UMAP...")

        # t-SNE visualization with fewer max_iter
        tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=500)
        tsne_embeds = tsne.fit_transform(normalized_doc_embeddings)

        plt.figure(figsize=(10,6))
        sns.scatterplot(x=tsne_embeds[:,0], y=tsne_embeds[:,1], hue=y_pred, palette='viridis', s=50, alpha=0.7)
        plt.title("t-SNE Clustering Visualization")
        plt.xlabel("t-SNE Component 1")
        plt.ylabel("t-SNE Component 2")
        plt.legend(title="Cluster")
        plt.savefig("uclustering.png")
        plt.show()

        # UMAP visualization
        umap_reducer = umap.UMAP(n_components=2, random_state=42)
        umap_embeds = umap_reducer.fit_transform(normalized_doc_embeddings)

        plt.figure(figsize=(10,6))
        sns.scatterplot(x=umap_embeds[:,0], y=umap_embeds[:,1], hue=y_pred, palette='viridis', s=50, alpha=0.7)
        plt.title("UMAP Clustering Visualization")
        plt.xlabel("UMAP Component 1")
        plt.ylabel("UMAP Component 2")
        plt.legend(title="Cluster")
        plt.savefig("ap_clustering.png")
        plt.show()

        # Evaluate clustering performance
        print("\nEvaluating clustering performance...")
        accuracy = utils.cluster_acc(label, y_pred)
        ari = adjusted_rand_score(label, y_pred)
        fmi = fowlkes_mallows_score(label, y_pred)

        print(f"Clustering Accuracy: {accuracy:.4f}")
        print(f"Adjusted Rand Index (ARI): {ari:.4f}")
        print(f"Fowlkes-Mallows Index (FMI): {fmi:.4f}")
