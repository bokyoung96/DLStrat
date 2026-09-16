"""Pure chart CNN, preserving the original CNNModel parameter layout."""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn


def init_weights(m: nn.Module) -> None:
    if isinstance(m, (nn.Conv2d, nn.Conv1d)):
        nn.init.xavier_uniform_(m.weight)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class Flatten(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class CNNModel(nn.Module):
    def __init__(
        self,
        layer_number: int,
        input_size: Tuple[int, int],
        inplanes: int,
        drop_prob: float,
        filter_size_list: List[Tuple[int, int]],
        stride_list: List[Tuple[int, int]],
        padding_list: List[Tuple[int, int]],
        dilation_list: List[Tuple[int, int]],
        max_pooling_list: List[Tuple[int, int]],
        batch_norm: bool = True,
        xavier: bool = True,
        lrelu: bool = True,
        conv_layer_chanls: Optional[List[int]] = None,
        regression_label: Optional[str] = None,
    ):
        super().__init__()
        self.input_size = input_size
        self.conv_layers = self._init_conv_layers(
            layer_number,
            inplanes,
            drop_prob,
            filter_size_list,
            stride_list,
            padding_list,
            dilation_list,
            max_pooling_list,
            batch_norm,
            lrelu,
            conv_layer_chanls,
        )
        fc_size = self._get_conv_layers_flatten_size()

        self.fc = (
            nn.Linear(fc_size, 1)
            if regression_label is not None
            else nn.Linear(fc_size, 2)
        )

        if xavier:
            self.apply(init_weights)

    @staticmethod
    def _conv_layer(
        in_chanl: int,
        out_chanl: int,
        filter_size: Tuple[int, int],
        stride: Tuple[int, int],
        padding: Tuple[int, int],
        dilation: Tuple[int, int],
        max_pooling: Tuple[int, int],
        lrelu: bool,
        batch_norm: bool,
    ) -> nn.Sequential:

        layers: List[nn.Module] = [
            nn.Conv2d(
                in_chanl,
                out_chanl,
                filter_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        ]
        if batch_norm:
            layers.append(nn.BatchNorm2d(out_chanl))
        layers.append(nn.LeakyReLU(negative_slope=0.01) if lrelu else nn.ReLU())

        if max_pooling and max_pooling != (1, 1):
            layers.append(nn.MaxPool2d(kernel_size=max_pooling))

        return nn.Sequential(*layers)

    def _init_conv_layers(
        self,
        layer_number: int,
        inplanes: int,
        drop_prob: float,
        filter_size_list: List[Tuple[int, int]],
        stride_list: List[Tuple[int, int]],
        padding_list: List[Tuple[int, int]],
        dilation_list: List[Tuple[int, int]],
        max_pooling_list: List[Tuple[int, int]],
        batch_norm: bool,
        lrelu: bool,
        conv_layer_chanls: Optional[List[int]],
    ) -> nn.Sequential:

        if conv_layer_chanls is None:
            conv_layer_chanls = [inplanes * (2**i) for i in range(layer_number)]

        layers = []
        prev_chanl = 1
        for i, out_chanl in enumerate(conv_layer_chanls):
            layer = self._conv_layer(
                prev_chanl,
                out_chanl,
                filter_size=filter_size_list[i],
                stride=stride_list[i],
                padding=padding_list[i],
                dilation=dilation_list[i],
                max_pooling=max_pooling_list[i],
                lrelu=lrelu,
                batch_norm=batch_norm,
            )
            layers.append(layer)
            prev_chanl = out_chanl

        layers.append(Flatten())
        layers.append(nn.Dropout(p=drop_prob))
        return nn.Sequential(*layers)

    def _get_conv_layers_flatten_size(self) -> int:
        dummy_input = torch.rand((1, 1, self.input_size[0], self.input_size[1]))
        with torch.no_grad():
            x = self.conv_layers(dummy_input)
        return x.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = self.fc(x)
        return x


class CNN(CNNModel):
    """CNN with three convolution blocks, fixed channels and dropout."""

    def __init__(self, window=20):
        channels = (32, 64, 128)
        heights = {5: 32, 20: 64, 60: 96}
        if window not in heights:
            raise ValueError("CNN window must be 5, 20 or 60.")
        kernels = {
            5: [(3, 2)] * 3,
            20: [(5, 3), (3, 3), (3, 3)],
            60: [(5, 3), (5, 3), (3, 3)],
        }[window]
        n = len(channels)
        super().__init__(
            n,
            (heights[window], window * 3),
            channels[0],
            0.3,
            kernels,
            [(1, 1)] * n,
            [(h // 2, w // 2) for h, w in kernels],
            [(1, 1)] * n,
            [(2, 1)] * n,
            conv_layer_chanls=list(channels),
        )
