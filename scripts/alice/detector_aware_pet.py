"""Detector-aware Point-Edge Transformer for ALICE reconstructed jets.

The model keeps physics and detector-response information separate until
cross-attention fusion.  It is deliberately independent from ``core.PET`` so
the existing PET baselines remain unchanged.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def _pair_mask(mask):
    """Return a [batch, query, key] attention mask for padded particles."""
    mask = tf.cast(mask, tf.bool)
    return tf.logical_and(mask[:, :, None], mask[:, None, :])


class TransformerBlock(layers.Layer):
    def __init__(self, width, num_heads, dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        self.norm1 = layers.LayerNormalization(epsilon=1e-5)
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=width // num_heads,
            dropout=dropout,
        )
        self.dropout1 = layers.Dropout(dropout)
        self.norm2 = layers.LayerNormalization(epsilon=1e-5)
        self.mlp = keras.Sequential(
            [
                layers.Dense(2 * width, activation="gelu"),
                layers.Dropout(dropout),
                layers.Dense(width),
            ],
            name="mlp",
        )
        self.dropout2 = layers.Dropout(dropout)

    def call(self, tokens, mask, training=False):
        pair_mask = _pair_mask(mask)
        updates = self.attention(
            self.norm1(tokens),
            self.norm1(tokens),
            attention_mask=pair_mask,
            training=training,
        )
        tokens = tokens + self.dropout1(updates, training=training)
        tokens = tokens + self.dropout2(
            self.mlp(self.norm2(tokens), training=training), training=training
        )
        return tokens * tf.cast(mask[:, :, None], tokens.dtype)


class LocalPhysicsGraphBlock(layers.Layer):
    """Dynamic k-nearest-neighbour update used only by the physics stream."""

    def __init__(self, width, neighbours=10, **kwargs):
        super().__init__(**kwargs)
        self.neighbours = neighbours
        self.edge_mlp = keras.Sequential(
            [layers.Dense(2 * width, activation="gelu"), layers.Dense(width, activation="gelu")],
            name="edge_mlp",
        )

    def call(self, coordinates, features, mask, training=False):
        # Padding is placed far away before the neighbour search.
        shifted = coordinates + 999.0 * tf.cast(~mask[:, :, None], coordinates.dtype)
        squared_norm = tf.reduce_sum(tf.square(shifted), axis=-1, keepdims=True)
        distance = squared_norm - 2.0 * tf.matmul(shifted, shifted, transpose_b=True)
        distance = distance + tf.transpose(squared_norm, perm=(0, 2, 1))
        _, indices = tf.nn.top_k(-distance, k=self.neighbours + 1)
        indices = indices[:, :, 1:]

        batch = tf.shape(features)[0]
        particles = tf.shape(features)[1]
        batch_indices = tf.tile(tf.reshape(tf.range(batch), (-1, 1, 1)), (1, particles, self.neighbours))
        gather_indices = tf.stack([batch_indices, indices], axis=-1)
        neighbours = tf.gather_nd(features, gather_indices)
        centres = tf.broadcast_to(features[:, :, None, :], tf.shape(neighbours))
        edges = self.edge_mlp(tf.concat([neighbours - centres, centres], axis=-1), training=training)
        return tf.reduce_mean(edges, axis=2) * tf.cast(mask[:, :, None], features.dtype)


class CrossAttentionBlock(layers.Layer):
    """Bidirectional cross-attention between physics and detector tokens."""

    def __init__(self, width, num_heads, dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        attention_kwargs = dict(
            num_heads=num_heads,
            key_dim=width // num_heads,
            dropout=dropout,
        )
        self.physics_norm = layers.LayerNormalization(epsilon=1e-5)
        self.detector_norm = layers.LayerNormalization(epsilon=1e-5)
        self.physics_to_detector = layers.MultiHeadAttention(**attention_kwargs)
        self.detector_to_physics = layers.MultiHeadAttention(**attention_kwargs)
        self.physics_mlp_norm = layers.LayerNormalization(epsilon=1e-5)
        self.detector_mlp_norm = layers.LayerNormalization(epsilon=1e-5)
        self.physics_mlp = keras.Sequential(
            [layers.Dense(2 * width, activation="gelu"), layers.Dropout(dropout), layers.Dense(width)],
            name="physics_mlp",
        )
        self.detector_mlp = keras.Sequential(
            [layers.Dense(2 * width, activation="gelu"), layers.Dropout(dropout), layers.Dense(width)],
            name="detector_mlp",
        )
        self.dropout = layers.Dropout(dropout)

    def call(self, physics, detector, particle_mask, detector_mask, training=False):
        physics_query_mask = tf.cast(particle_mask[:, :, None], tf.bool)
        detector_key_mask = tf.cast(detector_mask[:, None, :], tf.bool)
        physics_to_detector_mask = tf.logical_and(physics_query_mask, detector_key_mask)
        detector_to_physics_mask = tf.logical_and(
            tf.cast(detector_mask[:, :, None], tf.bool),
            tf.cast(particle_mask[:, None, :], tf.bool),
        )

        physics_update = self.physics_to_detector(
            self.physics_norm(physics),
            self.detector_norm(detector),
            attention_mask=physics_to_detector_mask,
            training=training,
        )
        detector_update = self.detector_to_physics(
            self.detector_norm(detector),
            self.physics_norm(physics),
            attention_mask=detector_to_physics_mask,
            training=training,
        )
        physics = physics + self.dropout(physics_update, training=training)
        detector = detector + self.dropout(detector_update, training=training)
        physics = physics + self.dropout(
            self.physics_mlp(self.physics_mlp_norm(physics), training=training), training=training
        )
        detector = detector + self.dropout(
            self.detector_mlp(self.detector_mlp_norm(detector), training=training), training=training
        )
        physics *= tf.cast(particle_mask[:, :, None], physics.dtype)
        detector *= tf.cast(detector_mask[:, :, None], detector.dtype)
        return physics, detector


class JetConditionedAttentionPool(layers.Layer):
    """Use jet-level context as a query over the fused particle tokens."""

    def __init__(self, width, num_heads, dropout=0.0, **kwargs):
        super().__init__(**kwargs)
        self.jet_embedding = keras.Sequential(
            [layers.Dense(width, activation="gelu"), layers.Dense(width, activation="gelu")],
            name="jet_embedding",
        )
        self.norm = layers.LayerNormalization(epsilon=1e-5)
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=width // num_heads,
            dropout=dropout,
        )
        self.output_norm = layers.LayerNormalization(epsilon=1e-5)

    def call(self, tokens, jet, mask, training=False):
        query = self.jet_embedding(jet)[:, None, :]
        attention_mask = tf.cast(mask[:, None, :], tf.bool)
        pooled = self.attention(
            query=query,
            value=self.norm(tokens),
            key=self.norm(tokens),
            attention_mask=attention_mask,
            training=training,
        )
        return self.output_norm(pooled[:, 0] + query[:, 0])


class DetectorAwarePET(keras.Model):
    """ALICE Q/G classifier with explicit physics/detector streams.

    ``detector16`` is required and uses this feature layout:
    physics:  [0:7]
    detector: [7:16] = TPC, TOF, beta, has_tpc, has_tof
    """

    def __init__(
        self,
        num_jet=4,
        num_classes=2,
        width=128,
        num_heads=4,
        physics_layers=2,
        detector_layers=2,
        fusion_layers=4,
        local_layers=2,
        dropout=0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if width % num_heads:
            raise ValueError("width must be divisible by num_heads")
        self.num_jet = num_jet
        self.num_classes = num_classes
        self.physics_embedding = keras.Sequential(
            [layers.Dense(2 * width, activation="gelu"), layers.Dense(width, activation="gelu")],
            name="physics_embedding",
        )
        self.detector_embedding = keras.Sequential(
            [layers.Dense(2 * width, activation="gelu"), layers.Dense(width, activation="gelu")],
            name="detector_embedding",
        )
        self.physics_blocks = [
            TransformerBlock(width, num_heads, dropout, name=f"physics_block_{index}")
            for index in range(physics_layers)
        ]
        self.detector_blocks = [
            TransformerBlock(width, num_heads, dropout, name=f"detector_block_{index}")
            for index in range(detector_layers)
        ]
        self.local_physics_blocks = [
            LocalPhysicsGraphBlock(width, name=f"local_physics_block_{index}")
            for index in range(local_layers)
        ]
        self.cross_blocks = [
            CrossAttentionBlock(width, num_heads, dropout, name=f"cross_block_{index}")
            for index in range(fusion_layers)
        ]
        self.fusion = layers.Dense(width, activation="gelu", name="fusion_embedding")
        self.pool = JetConditionedAttentionPool(width, num_heads, dropout, name="jet_conditioned_pool")
        self.classifier = keras.Sequential(
            [layers.Dense(width, activation="gelu"), layers.Dropout(dropout), layers.Dense(num_classes)],
            name="classifier",
        )
        self.loss_fn = keras.losses.CategoricalCrossentropy(from_logits=True)
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.accuracy_tracker = keras.metrics.CategoricalAccuracy(name="acc")

    @property
    def metrics(self):
        return [self.loss_tracker, self.accuracy_tracker]

    def encode(self, inputs, training=False):
        features = inputs["input_features"]
        particle_mask = tf.cast(inputs["input_mask"] > 0.5, tf.bool)
        if features.shape[-1] != 16:
            raise ValueError("DetectorAwarePET requires the 16-feature detector16 representation")

        physics = self.physics_embedding(features[:, :, :7], training=training)
        detector_features = features[:, :, 7:]
        detector = self.detector_embedding(detector_features, training=training)

        # A detector token is valid when at least TPC or TOF was measured.
        detector_available = tf.reduce_any(detector_features[:, :, -2:] > 0.5, axis=-1)
        detector_mask = tf.logical_and(particle_mask, detector_available)
        physics *= tf.cast(particle_mask[:, :, None], physics.dtype)
        detector *= tf.cast(detector_mask[:, :, None], detector.dtype)

        local_coordinates = inputs["input_points"]
        for block in self.local_physics_blocks:
            local_update = block(local_coordinates, physics, particle_mask, training=training)
            physics = (physics + local_update) * tf.cast(particle_mask[:, :, None], physics.dtype)
            # Subsequent graph layers use distances in the learned local space,
            # matching the dynamic-edge strategy of the PET baseline.
            local_coordinates = local_update

        for block in self.physics_blocks:
            physics = block(physics, particle_mask, training=training)
        for block in self.detector_blocks:
            detector = block(detector, detector_mask, training=training)
        for block in self.cross_blocks:
            physics, detector = block(
                physics, detector, particle_mask, detector_mask, training=training
            )

        fused = self.fusion(tf.concat([physics, detector], axis=-1), training=training)
        fused *= tf.cast(particle_mask[:, :, None], fused.dtype)
        return self.pool(fused, inputs["input_jet"], particle_mask, training=training)

    def call(self, inputs, training=False):
        return self.classifier(self.encode(inputs, training=training), training=training)

    def train_step(self, data):
        inputs, labels = data
        with tf.GradientTape() as tape:
            logits = self(inputs, training=True)
            loss = self.loss_fn(labels, logits)
            if self.losses:
                loss += tf.add_n(self.losses)
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        self.loss_tracker.update_state(loss)
        self.accuracy_tracker.update_state(labels, logits)
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data):
        inputs, labels = data
        logits = self(inputs, training=False)
        loss = self.loss_fn(labels, logits)
        self.loss_tracker.update_state(loss)
        self.accuracy_tracker.update_state(labels, logits)
        return {metric.name: metric.result() for metric in self.metrics}
