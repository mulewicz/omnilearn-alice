import tensorflow as tf


def prepare_pet_inputs(inputs):
    """
    Ensure that an input dictionary contains everything
    expected by the PET model.

    In classifier mode the dataloader does not provide
    input_time, although the PET model signature expects it.

    We therefore supply a dummy t = 0 for every jet.
    """

    if not isinstance(inputs, dict):
        return inputs

    inputs = dict(inputs)

    if "input_time" not in inputs:

        if "input_features" not in inputs:
            raise KeyError(
                "Cannot infer batch size because "
                "'input_features' is missing."
            )

        batch_size = tf.shape(
            inputs["input_features"]
        )[0]

        inputs["input_time"] = tf.zeros(
            shape=(batch_size, 1),
            dtype=tf.float32,
        )

    return inputs
