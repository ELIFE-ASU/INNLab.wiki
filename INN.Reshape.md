# CLASS `INN.Reshape(shape_in, shape_out)`

Reshape layer.

* `shape_in`: input shape, it can be `list`, `tuple`, or `torch.Size`
* `shape_out`: output shape

## Methods

### `forward(x, log_p0=0, log_det_J=0)`

Compute the forward pass. The output will be the reshaped `x`. If `compute_p=True`, `logp` and `logdet` will also returned.

### `inverse(y, **args)`

Compute the inverse of `y`. The `**args` is a placeholder for consistent format.