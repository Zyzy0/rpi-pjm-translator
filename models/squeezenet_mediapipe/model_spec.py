from torch import nn,Tensor,cat,flatten
import torch.nn.init as init


SPEC = {
    "id": "squeezenet_mediapipe",
    "group": "mediapipe",
    "view": "mediapipe",
    "input_kind": "image",
    "normalization": "imagenet",
}


class Fire(nn.Module):
    def __init__(self, input_planes:int, squeeze_planes:int,
                 expand1x1_planes:int, expand3x3_planes:int)->None:
        #input_planes - number of input planes
        #squeeze_planes - number of output planes for squeeze module
        #expand1x1_planes - number of 1x1 filters
        #expand3x3_planes - number of 3x3 filters
        super().__init__()
        self.input_planes=input_planes

        #Squeeze Layer
        self.squeeze_layer=nn.Conv2d(in_channels=input_planes,
                                     out_channels=squeeze_planes, kernel_size=1)
        self.squeeze_layer_activation=nn.ReLU(inplace=True)

        #Expand Layer
        #1X1 part
        self.expand1x1_layer=nn.Conv2d(in_channels=squeeze_planes,
                                       out_channels=expand1x1_planes, kernel_size=1)
        self.expand1x1_layer_activation=nn.ReLU(inplace=True)

        #3X3 part
        self.expand3x3_layer=nn.Conv2d(in_channels=squeeze_planes,
                                       out_channels=expand3x3_planes,
                                       kernel_size=3, padding=1)
        self.expand3x3_layer_activation=nn.ReLU(inplace=True)

    def forward(self,x:Tensor)->Tensor:

        x=self.squeeze_layer_activation(self.squeeze_layer(x))

        return cat([self.expand1x1_layer_activation(self.expand1x1_layer(x)),
               self.expand3x3_layer_activation(self.expand3x3_layer(x))
               ],1)

class SqueezeNet(nn.Module):

    def __init__(self, number_of_classes:int=26, dropout_prob:float=0.5)->None:
        super().__init__()
        self.number_of_classes=number_of_classes
        self.features=nn.Sequential(
            nn.Conv2d(in_channels=3,out_channels=96,kernel_size=7,stride=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),

            Fire(input_planes=96, squeeze_planes=16, expand1x1_planes=64, expand3x3_planes=64),
            Fire(input_planes=128, squeeze_planes=16, expand1x1_planes=64, expand3x3_planes=64),
            Fire(input_planes=128, squeeze_planes=32, expand1x1_planes=128, expand3x3_planes=128),

            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),

            Fire(input_planes=256, squeeze_planes=32, expand1x1_planes=128, expand3x3_planes=128),
            Fire(input_planes=256, squeeze_planes=48, expand1x1_planes=192, expand3x3_planes=192),
            Fire(input_planes=384, squeeze_planes=48, expand1x1_planes=192, expand3x3_planes=192),
            Fire(input_planes=384, squeeze_planes=64, expand1x1_planes=256, expand3x3_planes=256),

            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            Fire(input_planes=512, squeeze_planes=64, expand1x1_planes=256, expand3x3_planes=256),
        )

        final_conv=nn.Conv2d(in_channels=512, out_channels=self.number_of_classes, kernel_size=1)

        self.classifier=nn.Sequential(
            nn.Dropout(p=dropout_prob),
            final_conv,
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(output_size=(1,1))
            )

        #Weights initialization
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                if module is final_conv:
                    init.normal_(module.weight, mean=0.0, std=0.01)
                else:
                    init.kaiming_uniform_(module.weight)
                if module.bias is not None:
                    init.constant_(module.bias, 0)

    def forward(self, x:Tensor)->Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return flatten(x, 1)


def build_model(num_classes: int, input_shape: tuple[int, ...]) -> nn.Module:
    return SqueezeNet(number_of_classes=num_classes)
