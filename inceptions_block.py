import torch 
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Callable, Optional

class InceptionConv_with_norm(nn.Module):
    def __init__(
            self,
            in_channels : int,
            out_channels : int,
            **kwargs
    ) ->None:
        super(InceptionConv_with_norm,self).__init__()
        self.conv=nn.Conv2d(in_channels,out_channels,**kwargs)
        self.batch_norm=nn.BatchNorm2d(out_channels,eps=0.001)

    def forward(self,x):
        return F.relu(self.batch_norm(self.conv(x)),replace=True)


class InceptionConv_basic(nn.Module):
    """Conv-ReLU unit used by the original Inception v1 block."""

    def __init__(self, in_channels: int, out_channels: int, **kwargs) -> None:
        super(InceptionConv_basic,self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, **kwargs)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv(x))





class InceptionBlock(nn.Module):
    def __init__(
            self,
        in_channels: int,
        ch1x1 :int,
        ch3x3 :int,
        ch3x3_red :int,
        ch5x5 :int,
        ch5x5_red :int,
        pool_project_channels :int,
        conv_block : Optional[Callable[..., nn.Module]] =None,
        ) ->None:
        super(InceptionBlock,self).__init__()

         #Here, we can choose to use convolutional blocks containing batch_norm2d by entering conv_block parameters
        if conv_block is None:
            conv_block=InceptionConv_basic
        
        self.branch1=conv_block(in_channels,ch1x1,kernel_size=1)
        self.branch3=nn.Sequential(
            conv_block(in_channels,ch3x3_red,kernal_size=1),
            conv_block(ch3x3_red,ch3x3,kernal_size=3,padding=1)
        )
        self.branch5=nn.Sequential(
            conv_block(in_channels,ch5x5_red,kernal_size=1),
            conv_block(ch5x5_red,ch5x5,kernal_size=5,padding=2)
        )
        self.branch_pool=nn.Sequential(
            nn.MaxPool2d(kernel_size=3,stride=1,padding=1),
            conv_block(in_channels,pool_project_channels,kernal_size=1)
        )

    def _forward(self,x : torch.Tensor) ->list[torch.Tensor]:
        b1=self.branch1(x)
        b3=self.branch3(x)
        b5=self.branch5(x)
        p=self.branch_pool(x)

        outputs=[b1,b3,b5,p]
        return outputs
    def forward(self,x : torch.Tensor) ->torch.Tensor:
        outputs=self._forward(x)
        return torch.cat(outputs,dim=1)
