"""
Compatibility layer for OmniLearn.

Uses real Horovod when installed. Otherwise provides a single-process
implementation suitable for local CPU/macOS GPU training.
"""

import tensorflow as tf

try:
    import horovod.tensorflow.keras as hvd
    HOROVOD_AVAILABLE = True
except ModuleNotFoundError:
    HOROVOD_AVAILABLE = False

    class _LocalCallbacks:
        @staticmethod
        def BroadcastGlobalVariablesCallback(root_rank=0):
            # With one process there are no variables to broadcast.
            return tf.keras.callbacks.LambdaCallback()

        @staticmethod
        def MetricAverageCallback():
            # With one process there are no metrics to average.
            return tf.keras.callbacks.LambdaCallback()

    class _LocalHorovod:
        callbacks = _LocalCallbacks()

        @staticmethod
        def init():
            return None

        @staticmethod
        def rank():
            return 0

        @staticmethod
        def local_rank():
            return 0

        @staticmethod
        def size():
            return 1

        @staticmethod
        def DistributedOptimizer(optimizer):
            # No gradient synchronization is needed for one process.
            return optimizer

    hvd = _LocalHorovod()
