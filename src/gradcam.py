"""Workflow: Generate Grad-CAM. Highlights the regions that raised the score of a class."""
import cv2
import keras
import numpy as np
import tensorflow as tf

LAST_CONV = "top_activation"


def make(full):
    """Reuse one two-output model instead of rebuilding it for every image."""
    return keras.Model(full.input, [full.get_layer(LAST_CONV).output,
                                    full.get_layer("image_embedding").output])


def heatmap(cam_model, classifier, image, class_index):
    """All zeros means no region of the photo supported this class."""
    kernel, bias = classifier.weights
    x = tf.convert_to_tensor(image[None], dtype=tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x)
        conv, embedding = cam_model(x, training=False)
        # Class score before the softmax, so evidence for other classes does not cancel it out.
        score = tf.reduce_sum(embedding * kernel[:, class_index], axis=1) + bias[class_index]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.einsum("bhwc,bc->bhw", conv, weights))[0].numpy()
    cam = cv2.resize(cam, image.shape[1::-1], interpolation=cv2.INTER_CUBIC).clip(0)
    return cam / cam.max() if cam.max() > 0 else cam


def overlay(image, cam, alpha=0.45):
    color = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    strength = alpha * cam[..., None]            # cold areas keep the original skin tone
    return np.uint8(image * (1 - strength) + color * strength)
