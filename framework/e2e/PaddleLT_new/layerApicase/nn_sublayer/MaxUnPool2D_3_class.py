import numpy as np
import paddle


class LayerCase(paddle.nn.Layer):
    """
    case名称: MaxUnPool2D_3
    api简介: 2维最大逆池化
    """

    def __init__(self):
        super(LayerCase, self).__init__()
        self.func = paddle.nn.MaxUnPool2D(kernel_size=4, padding=2, stride=2, )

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
        paddle.static.InputSpec(shape=(-1, -1, 40, 40), dtype=paddle.float32, stop_gradient=False), 
        paddle.static.InputSpec(shape=(-1, -1, 40, 40), dtype=paddle.int32, stop_gradient=True), 
    )
    return inputspec

def create_tensor_inputs():
    """
    paddle tensor
    """
    inputs = (paddle.to_tensor(-1 + (1 - -1) * np.random.random([2, 4, 40, 40]).astype('float32'), dtype='float32', stop_gradient=False), paddle.to_tensor(np.random.randint(0, 20, [2, 4, 40, 40]).astype('int32'), dtype='int32', stop_gradient=False), )
    return inputs


def create_numpy_inputs():
    """
    numpy array
    """
    # Use the same data for the pooling values and flattened, in-range indices.
    raw = np.random.RandomState(33).randn(2, 4, 78, 78).astype('float32')
    padded = np.pad(raw, ((0, 0), (0, 0), (2, 2), (2, 2)), constant_values=-np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (4, 4), axis=(2, 3))
    cells = windows[:, :, ::2, ::2].reshape(2, 4, 40, 40, -1)
    pos = cells.argmax(-1)
    row = np.arange(40)[:, None] * 2 + pos // 4 - 2
    col = np.arange(40)[None, :] * 2 + pos % 4 - 2
    return cells.max(-1), (row * 78 + col).astype('int32')

