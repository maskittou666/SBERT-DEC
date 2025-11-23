
import tensorflow as tf
from keras import backend as K
from keras.initializers import *
from keras.models import *
from keras.layers import *
from keras.optimizers import *
from sklearn.cluster import KMeans
import os
import numpy as np
import utils

class ClusterLayer(Layer):
    def __init__(self, output_dim, input_dim=384, weights=None, alpha=1.0, **kwargs):
        self.output_dim = output_dim
        self.input_dim = input_dim  # Adjusted for SBERT
        self.alpha = alpha
        self.initial_weights = weights
        self.input_spec = [InputSpec(ndim=2)]
        kwargs['input_shape'] = (self.input_dim,)
        super(ClusterLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        input_dim = input_shape[1]
        self.input_spec = [InputSpec(dtype='float32', shape=(None, input_dim))]
        self.W = tf.Variable(self.initial_weights, dtype=tf.float32)
        self._trainable_weights = [self.W]  # Use a private variable instead

    def call(self, x, mask=None):
        q = 1.0 / (1.0 + K.sqrt(K.sum(K.square(K.expand_dims(x, 1) - self.W), axis=2)) ** 2 / self.alpha)
        q = q ** ((self.alpha + 1.0) / 2.0)
        q = K.transpose(K.transpose(q) / K.sum(q, axis=1))
        return q

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.output_dim)

class DeepEmbeddingClustering(object):
    def __init__(self, args, n_clusters, alpha=1.0, cluster_centroid=None):
        self.n_clusters = n_clusters
        self.input_dim = 384  # Adjusted for SBERT
        self.alpha = alpha
        self.pretrained_weights_path = os.path.join(args.save_weight_path, "ae_weights_{}.h5".format(args.dataset))
        self.cluster_centroid = cluster_centroid
        self.batch_size = args.dec_batch_size
        self.learning_rate = args.dec_lr
        self.encoders_dims = [self.input_dim, 500, 500, 2000, 50]
        self.input_layer = Input(shape=(self.input_dim,), name='input')
        self.dropout_fraction = 0.2
        self.layer_wise_autoencoders = []
        self.encoders = []
        self.decoders = []
        for i in range(1, len(self.encoders_dims)):
            encoder_activation = 'linear' if i == (len(self.encoders_dims) - 1) else 'selu'
            encoder = Dense(self.encoders_dims[i], activation=encoder_activation,
                            kernel_initializer=RandomNormal(mean=0.0, stddev=0.01, seed=None),
                            bias_initializer='zeros', name='encoder_dense_%d' % i)
            self.encoders.append(encoder)
            decoder_index = len(self.encoders_dims) - i
            decoder_activation = 'linear' if i == 1 else 'selu'
            decoder = Dense(self.encoders_dims[i - 1], activation=decoder_activation,
                            kernel_initializer=RandomNormal(mean=0.0, stddev=0.01, seed=None),
                            bias_initializer='zeros',
                            name='decoder_dense_%d' % decoder_index)
            self.decoders.append(decoder)
        self.encoder = Sequential(self.encoders)
        self.encoder.compile(loss='mse', optimizer=Adam(learning_rate=self.learning_rate))
        self.decoders.reverse()
        self.autoencoder = Sequential(self.encoders + self.decoders)
        self.autoencoder.compile(loss='mse', optimizer=Adam(learning_rate=self.learning_rate))
        if os.path.isfile(self.pretrained_weights_path):
            self.autoencoder.load_weights(self.pretrained_weights_path)
            print("Loaded pre-trained AE")

    def initialize(self, args, x_data, layerwise_pretrain_iters=10, finetune_iters=200):
        if not os.path.isfile(self.pretrained_weights_path):
            print('Pretraining autoencoder...')
            self.autoencoder.fit(x_data, x_data,
                                 batch_size=self.batch_size,
                                 epochs=finetune_iters)
        print('Initializing cluster centers with K-Means.')
        kmeans = KMeans(n_clusters=self.n_clusters, n_init=20)
        self.y_pred = kmeans.fit_predict(self.encoder.predict(x_data))
        self.cluster_centroid = kmeans.cluster_centers_
        self.dec_model = Sequential([self.encoder,
                                     ClusterLayer(self.n_clusters, weights=self.cluster_centroid, name='dec')])
        self.dec_model.compile(loss='kullback_leibler_divergence', optimizer=Adam(learning_rate=0.0001))

    def cluster(self, args, x_data, y_data=None, test=False):
        print("🔍 Running clustering on embedded data...")
        # Perform K-Means clustering on the embedded data
        kmeans = KMeans(n_clusters=self.n_clusters, n_init=20, random_state=42)
        y_pred = kmeans.fit_predict(x_data)

        # Print clustering results
        print(f"✅ Clustering Completed. Predicted Clusters: {len(set(y_pred))}")
        return y_pred
