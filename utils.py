import os
import math
import numpy as np
from sklearn.cluster import KMeans
from keras import callbacks
from scipy.optimize import linear_sum_assignment

def make_directory_doc(args):
    if not os.path.exists(args.save_weight_path):
        os.makedirs(args.save_weight_path)
    if not os.path.exists(args.save_log_path):
        os.makedirs(args.save_log_path)
    if not os.path.exists(args.save_embedding_vector):
        os.makedirs(args.save_embedding_vector)

def get_callbacks_doc(args):
    lr_decay = callbacks.LearningRateScheduler(schedule=lambda epoch: args.doc_lr * math.pow(0.5, math.floor((1+epoch)/args.doc_decay_step)))
    log = callbacks.CSVLogger(os.path.join(args.save_log_path, "sbert_log_{}.csv".format(args.dataset)))
    checkpoint = callbacks.ModelCheckpoint(os.path.join(args.save_weight_path,
                                                        "sbert_weights_{}.h5".format(args.dataset)),
                                           monitor='loss',
                                           save_best_only=True,
                                           save_weights_only=True,
                                           verbose=1,
                                           mode='min')
    early_stopping = callbacks.EarlyStopping(monitor='loss', mode='min', patience=30)
    return [log, lr_decay, checkpoint, early_stopping]

def cluster_acc(y_true, y_pred):
    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max())+1
    w = np.zeros((D, D), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1
    ind = linear_sum_assignment(w.max() - w)
    ind = list(zip(ind[0], ind[1]))
    accuracy = sum([w[i, j] for i, j in ind])*1.0/y_pred.size, w
    return accuracy[0]

def normalization_vector(embedding_vector):
    norm = np.sqrt(np.sum(np.square(embedding_vector), axis=1))
    norm = np.expand_dims(norm, axis=-1)
    normalized_doc_embeddings = embedding_vector / norm
    return normalized_doc_embeddings

def check_kmean_accuracy(normalized_doc_embeddings, label):
    print("Running K-Means clustering on SBERT embeddings...")
    kmeans = KMeans(n_clusters=len(np.unique(label)), n_init=20, random_state=42)
    y_pred = kmeans.fit_predict(normalized_doc_embeddings)
    accuracy = cluster_acc(label, y_pred)
    print("K-means Accuracy using SBERT embeddings: {:.4f}".format(accuracy))

from sklearn.metrics import adjusted_rand_score, fowlkes_mallows_score

def evaluate_clustering(y_true, y_pred):
    ari = adjusted_rand_score(y_true, y_pred)
    fmi = fowlkes_mallows_score(y_true, y_pred)
    print(f"Adjusted Rand Index (ARI): {ari:.4f}")
    print(f"Fowlkes-Mallows Index (FMI): {fmi:.4f}")
    return ari, fmi
