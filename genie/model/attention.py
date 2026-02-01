import torch
import torch.nn as nn
from einops import rearrange , pack ,unpack , repeat

from typing import Optional 

from flash_attn import flash_attn_func

from genie.utils import default , exists
from genie.model.model_utils import MultiRotatoryEmbedding

class Attention(nn.Module):

  def __init__(
      self,
      input_dim : int,
      num_heads : int,
      head_dim : int,
      dtype : torch.dtype = torch.float16
  ):
    
    super().__init__()

    self.num_heads = num_heads
    self.head_dim = head_dim


    self.Wq = nn.Linear(input_dim , num_heads * head_dim , bias=False , dtype=dtype)
    self.Wk = nn.Linear(input_dim , num_heads * head_dim , bias=False , dtype=dtype)
    self.Wv = nn.Linear(input_dim , num_heads * head_dim , bias=False , dtype=dtype)

    self.output_projection = nn.Linear(num_heads * head_dim , input_dim , bias=False , dtype=dtype)

    self.prenorm = nn.LayerNorm(input_dim , eps=1e-6 , dtype=dtype)

  def forward(
      self,
      query : torch.Tensor,
      key : torch.Tensor | None = None,
      value : torch.Tensor | None = None,
      casual : bool = False
  ):
    query = self.prenorm(query)

    key = default(key , query)
    value = default(value , query)

    Q = self.Wq(query)
    K = self.Wk(key)
    V = self.Wv(value)

    attention_output = flash_attn_func(Q , K , V , causal=casual)
    
    output = self.output_projection(attention_output)

    return output
  



class SpatialAttention(nn.Module):

  def __init__(
      self,
      input_dim: int,
      num_heads : int,
      head_dim : int,
      output_dim : Optional[int] = None,
      transpose : bool = False,
      dtype : torch.dtype = torch.float16
  ):
    
    super().__init__()

    self.transpose = transpose
    self.output_dim = default(output_dim , input_dim)

    self.attention = Attention(
      input_dim=input_dim,
      num_heads=num_heads,
      head_dim=head_dim,
      dtype=dtype
    )

    self.embedding = MultiRotatoryEmbedding(
      dim=input_dim,
      kind="2d",
    )

    
  def forward(
      self,
      video : torch.Tensor,
      condition : torch.Tensor | None = None,
      casual : bool = False
  ):
    
    pattern = 'b c ... h w' if self.transpose else 'b ... h w c'

    video_tensor = rearrange(video , f'{pattern} -> b ... h w c') # we want channel at last

    bs , *t , h , w , c = video_tensor.shape

    video_tensor , t_ps = pack([video_tensor] , '* h w c')
    video_tensor , s_ps = pack([video_tensor] , 'b * c')

    condition = repeat(condition , 'b hw c -> (b t) hw c' , t=t if exists(condition) else None)


    attention_out = self.attention(video_tensor , key=condition , casual=casual)

    out = unpack(attention_out , s_ps , 'b * c')[0]
    out = unpack(attention_out , t_ps , '* h w c')[0]

    return rearrange(out , f'b ... h w c -> {pattern}')
  

class TemporalAttention(nn.Module):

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

    output_dim = default(output_dim , input_dim)

    self.attention = Attention(
      input_dim=input_dim,
      num_heads=num_heads,
      head_dim=head_dim,
      dtype=dtype
    )

    self.embedding = MultiRotatoryEmbedding(
      dim=input_dim,
      kind="1d",
    )

    self.transpose = transpose


  def forward(
    self,
    video : torch.Tensor,
    condition : torch.Tensor | None = None,
    causal : bool = False
  ):
    
    pattern = 'b c t h w' if self.transpose else ' b t h w c'
    #attn over time
    video_tensor = rearrange(video , f'{pattern} -> b h w t c')

    b , h , w , *_ = video_tensor.shape

    video_tensor , ps = pack([video_tensor] , '* t c')

    condition = repeat(condition , 'b t c -> (b h w) t c' , h=h , w=w) if exists(condition) else None

    attention_out = self.attention(video_tensor , key=condition , casual=causal)

    out = unpack(attention_out , ps , '* t c')[0]

    return rearrange(out , f'b h w t c -> {pattern}')
  

    

  