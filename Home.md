![INNLab Logo](https://github.com/ELIFE-ASU/INNLab/raw/main/images/INNLab.png)

INNLab is an invertible neural network (INN) library for easier implementation of INNs. Using INNLab, you can easily build INNs and compose multiple types of INNs together for complex tasks.

INNLab has similar structure and format as [PyTorch](https://pytorch.org/docs/stable/index.html), which makes it easier to getting start with.

* [[Analogy to PyTorch]]

## INNLab API

* INN layers
  * [[INN.Nonlinear]]
  * [[INN.Linear]]
  * [[INN.Conv1d]]
  * [[INN.Conv2d]]
  * [[INN.Reshape]]
  * [[INN.PixelShuffle1d]]
  * [[INN.PixelShuffle2d]]
  * [[INN.ResizeFeatures]]
  * [[INN.EUNN]]
  * [[INN.BatchNorm1d]]
  * [[INN.BatchNorm2d]]
* Kernel layers
  * [[INN.NoiseKernel]]
* Containers
  * [[INN.Sequential]]