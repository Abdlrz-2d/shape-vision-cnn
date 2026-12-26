"""Train a convolutional classifier for noisy horizontal and vertical bars."""
import argparse
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def dataset(n, seed, noise=.16):
    rng = np.random.default_rng(seed)
    images = rng.normal(0, noise, (n, 16, 16))
    labels = rng.integers(2, size=n)
    for image, label in zip(images, labels):
        pos = rng.integers(2, 13)
        target = image.T if label else image
        target[pos:pos+2, 1:15] += 1
    return np.clip(images, 0, 1), labels


def patches(images):
    return sliding_window_view(images, (3, 3), axis=(1, 2)).reshape(len(images), -1, 9)


def forward(x, kernels, head):
    features = np.maximum(x @ kernels, 0)
    pooled = features.mean(1)
    logits = pooled @ head
    scores = np.exp(logits-logits.max(1, keepdims=True))
    return scores/scores.sum(1, keepdims=True), features, pooled


def train(images, labels, epochs=30):
    rng = np.random.default_rng(8)
    kernels = rng.normal(0, .45, (9, 12))
    head = rng.normal(0, .3, (12, 2))
    x = patches(images)
    for _ in range(epochs):
        for batch in np.array_split(rng.permutation(len(x)), max(1, len(x)//32)):
            xb = x[batch]
            p, features, pooled = forward(xb, kernels, head)
            delta = (p - np.eye(2)[labels[batch]]) / len(batch)
            grad = (delta @ head.T)[:, None, :] * (features > 0) / features.shape[1]
            kernels -= .8 * (xb.reshape(-1, 9).T @ grad.reshape(-1, 12))
            head -= .8 * pooled.T @ delta
    return kernels, head


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", help="Bright bar on dark background")
    args = parser.parse_args()
    model = train(*dataset(256, 1))
    for noise in (.16, .45):
        x, y = dataset(128, 2, noise)
        pred = forward(patches(x), *model)[0].argmax(1)
        print("Noise", noise, "accuracy", np.mean(pred == y))
    if args.image:
        from PIL import Image
        with Image.open(args.image) as im:
            x = np.asarray(im.convert("L").resize((16,16)))/255
        print("Horizontal / vertical", forward(patches(x[None]), *model)[0][0])
