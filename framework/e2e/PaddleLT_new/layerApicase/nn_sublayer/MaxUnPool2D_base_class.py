import numpy as np
import paddle


class LayerCase(paddle.nn.Layer):
    """
    case名称: MaxUnPool2D_base
    api简介: 2维最大逆池化
    """

    def __init__(self):
        super(LayerCase, self).__init__()
        self.func = paddle.nn.MaxUnPool2D(kernel_size=2, stride=2, padding=0, )

    def forward(self, data, indices, ):
        """
        forward
        """

        paddle.seed(33)
        np.random.seed(33)
        out = self.func(data, indices, )
        return out



def create_inputspec(): 
    inputspec = ( 
        paddle.static.InputSpec(shape=(-1, -1, 5, 5), dtype=paddle.float32, stop_gradient=False), 
        paddle.static.InputSpec(shape=(-1, -1, 5, 5), dtype=paddle.int32, stop_gradient=True), 
    )
    return inputspec

def create_tensor_inputs():
    """
    paddle tensor
    """
    inputs = (paddle.to_tensor(-1 + (1 - -1) * np.random.random([2, 3, 5, 5]).astype('float32'), dtype='float32', stop_gradient=False), paddle.to_tensor(np.random.randint(0, 20, [2, 3, 5, 5]).astype('int32'), dtype='int32', stop_gradient=False), )
    return inputs


def create_numpy_inputs():
    """
    numpy array
    """
    # Use the same data for the pooling values and flattened, in-range indices.
    raw = np.random.RandomState(33).randn(2, 3, 10, 10).astype('float32')
    padded = np.pad(raw, ((0, 0), (0, 0), (0, 0), (0, 0)), constant_values=-np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2, 2), axis=(2, 3))
    cells = windows[:, :, ::2, ::2].reshape(2, 3, 5, 5, -1)
    pos = cells.argmax(-1)
    row = np.arange(5)[:, None] * 2 + pos // 2 - 0
    col = np.arange(5)[None, :] * 2 + pos % 2 - 0
    return cells.max(-1), (row * 10 + col).astype('int32')

