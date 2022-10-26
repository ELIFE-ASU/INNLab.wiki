# CLASS `INN.EUNN(dim, deepth=None, complex_space=False, method='tunable')` [[source]](https://github.com/ELIFE-ASU/INNLab/blob/a41288b40ed71bbbbd1a431cfd20efbadf81aa86/INN/EUNN/eunn.py#L79)

The Tunable Efficient Unitary Neural Network (EUNN) Layer. This is a parametrization of unitary matrices.

> Reference: Jing, L., Shen, Y., Dubček, T., Peurifoy, J., Skirlo, S., LeCun, Y., Tegmark, M., & Soljačić, M. (2017). Tunable Efficient Unitary Neural Networks (EUNN) and their application to RNNs. *ArXiv:1612.05231* [Cs, Stat]. http://arxiv.org/abs/1612.05231

* `dim`: dimension of the input feature
* `deepth`: the depth of rotation transformations. `deepth=dim` by default (`None`)
* `complex_space`: Using complex space if `complex_space`
* `method`: Currently only support `'tunable'`

## Methods

### `forward(input, log_p0=0, log_det_J_=0)`

Compute the result `y`. If `compute_p=True`, it will return `y`, `logp` and `log_detJ`.

### `inverse(y, **args)`

Compute the inverse of `y`. `**args` is only a place-holder for consistency.

### `get_matrix()`

Return the unitary matrix.