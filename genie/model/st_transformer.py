"""
Spatio-Temporal Transformer implementation
from paper : https://arxiv.org/abs/2001.0290

modified to take video tensor as input rather than graph based as done in paper


"""
import torch
import torch.nn as nn

from einops.layers.torch import Rearrange

from genie.model.attention import SpatialAttention , TemporalAttention

from genie.utils import default , exists

class FeedForwardBlock(nn.Module):

  def __init__(
    self,
    input_dim : int,
    hidden_dim : int,
    output_dim : int | None = None,
    activation_function : nn.Module = nn.GELU,
    dtype : torch.dtype = torch.float16
  ):

    
    super().__init__()

    output_dim = default(output_dim , input_dim)
    
    self.linear_1 = nn.Linear(input_dim , hidden_dim , bias=False , dtype=dtype)
    self.linear_2 = nn.Linear(input_dim , hidden_dim , bias=False , dtype=dtype)
    self.linear_3 = nn.Linear(hidden_dim , output_dim , bias=False , dtype=dtype)
    
    self.act_fn = activation_function

  def forward(self , x : torch.Tensor):

    out = self.act_fn(self.linear_1(x))
    out = self.linear_3(self.linear_2(x) + out)

    return out
  


class SpaceTimeAttention(nn.Module):

  def __init__(
    self,
    num_heads : int,
    head_dim : int,
    input_dim : int,
    output_dim : int | None = None,
    transpose : bool = False,
    dtype : torch.dtype = torch.float16
  ):
    
    super().__init__()


    self.spatial_attention = SpatialAttention(
      input_dim=input_dim,
      num_heads=num_heads,
      head_dim=head_dim,
      output_dim=output_dim,
      transpose=transpose,
      dtype=dtype
    )

    self.temporal_attention = TemporalAttention(
      num_heads=num_heads,
      head_dim=head_dim,
      input_dim=input_dim,
      output_dim=output_dim,
      transpose=transpose,
      dtype=dtype
    )


    self.ffn_block = FeedForwardBlock(
      input_dim=input_dim,
      hidden_dim= input_dim * 3,
      output_dim=output_dim,
      dtype=dtype
    )

    pattern = 'b c t h w' if transpose else 'b t h w c'

    self.ffn = nn.Sequential(
      Rearrange(f'{pattern} -> b c t h w')
      self.ffn_block,
      Rearrange(f'b c t h w -> {pattern}')  
    )

    self.in_channel = input_dim
    self.out_channel = num_heads * head_dim

    space_hidden_dim = head_dim * num_heads
    time_hidden_dim = head_dim * num_heads

    self.space_skip = nn.Conv3d(input_dim , space_hidden_dim , 1) 
    self.ffn_skip = nn.Conv3d(time_hidden_dim , output_dim , 1) if exists(output_dim) and time_hidden_dim != output_dim else nn.Identity()

  def forward(
    self,
    video : torch.Tensor,
    condition : torch.Tensor| tuple[torch.Tensor , torch.Tensor] | None = None,
    casual : bool = False
  ):
    
    if not isinstance(condition , tuple):
      condition = (condition , condition)

    space_condition , time_condition = condition

    video = self.spatial_attention(
      video,
      condition=space_condition,
      casual=casual
    ) + self.space_skip(video)

    video = self.temporal_attention(
      video,
      condition=condition,
      casual=casual
    ) + video

    video = self.ffn(video) + self.ffn_skip(video)

    return video
  
  

    



