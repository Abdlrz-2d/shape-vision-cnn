# Shape Vision CNN

Train a convolutional network from scratch to distinguish horizontal and vertical bars.

## Quick start

Use Python 3.12 from the repository root. A virtual environment is recommended.

```sh
python -m pip install -r requirements.txt
python app.py
python -m unittest -v
```

Additional example (see prerequisites below):

```sh
python app.py --image bar.png
```

## How it works

Extract 3 by 3 patches, learn 12 shared kernels, apply ReLU, spatial mean pooling and softmax. Both layers receive backpropagated gradients. Optional image input uses Pillow.

See [app.py](app.py) for `train` and [test_app.py](test_app.py) for the 2 tests.

## Reference run

Accuracy 1.0 on 128 generated images at each of two noise levels.

## Scope

Only two synthetic classes. A photo of any other object is still assigned a class.
