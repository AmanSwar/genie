import torch
import torch.nn as nn

from typing import Literal
from einops import rearrange , repeat , einsum

from genie.utils import default , Int

class PositionalEmbedding(nn.Module):

  def __init__(
      self,
      seq_len : int,
      embed_dim : int,
      dropout : float = 0.1,
  ):
    
    super().__init__()

    self.embed_dim = embed_dim
    self.seq_len = seq_len

    self.position_embeddings = nn.Parameter(torch.zeros(seq_len , seq_len))
    self.layer_norm = nn.LayerNorm(embed_dim + seq_len)
    self.dropout = nn.Dropout(dropout)


    nn.init.trunc_normal_(self.position_embeddings , std=0.02)


  def forward(self , x , train=True):

    batch_size , seq_len , _ = x.shape

    pos_embed = self.position_embeddings[:seq_len , :seq_len].unsqueeze(0)
    pos_embed = pos_embed.expand(batch_size , -1 , -1)

    output = torch.cat([x , pos_embed] , dim=-1)
    output = self.layer_norm(output)
    output = self.dropout(output)
    
    return output
  


class LayerNorm4D(nn.Module):

  def __init__(
      self,
      num_features : int,
  ):
    
    super().__init__()

    self.gamma = nn.Parameter(torch.ones(1 , 1 , 1 , num_features))
    self.beta = nn.Parameter(torch.zeros(1 , 1 , 1 , num_features))

  def forward(self , x : torch.Tensor):

    mean = x.mean(dim=[2,3] , keepdim=True)
    var = x.var(dim=[2,3] , keepdim=True , unbiased=False)

    x_norm = (x - mean) / torch.sqrt(var + 1e-6)

    return x_norm * self.gamma + self.beta
  

from math import pi
class MultiRotatoryEmbedding(nn.Module):
   
  def __init__(
    self,
    dim : int,
    kind : Literal["1d" , "2d" , "const"] = "1d",
    theta = 100000.0,
    max_freq = 10,
    num_freq = 1,
    learned_freq = False,
  ):
    
    super(MultiRotatoryEmbedding , self).__init__()

    self.dim = dim
    self.kind = kind
    self.theta = theta
    self.max_freq = max_freq
    self.num_freq = num_freq
    self.learned_freq = learned_freq

    match kind:
      case "1d":
        freq = 1. / (theta ** (torch.arange(0 , dim , 2)[:(dim // 2)].float() / dim))
      case "2d":
        freq = torch.linspace(1. , max_freq / 2 , dim // 2) * pi
      
      case "const":
        freq = torch.ones(num_freq).float()

    self.freq = nn.Parameter(freq , requires_grad=learned_freq)

    self.interpolation_factor = 1.0

  def forward(
    self,
    seq : torch.Tensor,
    seq_dim : Int = None,
    offset : int = 0
  ):
    
    seq_dim = default(seq_dim , -2)
    seq_len = seq.size(seq_dim)

    pos = (torch.arange(seq_len , device=self.freq.device) + offset) / self.interpolation_factor

    freq = einsum(pos, self.freq, '..., f -> ... f')
    freq = repeat(freq, '... n -> ... (n r)', r = 2)
    
    if seq_dim == -3: freq = rearrange(freq, 'n d -> n 1 d')
    
    # Apply rotary embedding
    return self.apply(freq, seq, seq_dim = seq_dim)
  
  def apply(
        self,
        freq : torch.Tensor,
        seq  : torch.Tensor,
        start_index : int = 0,
        scale : float = 1.,
        seq_dim : int = -2
    ) -> torch.Tensor:
        dtype = seq.dtype

        if seq.ndim == 3:
            seq_len = seq.shape[seq_dim]
            freq = freq[-seq_len:]

        rot_dim = freq.shape[-1]
        end_index = start_index + rot_dim

        assert rot_dim <= seq.shape[-1], f'feature dimension {seq.shape[-1]} is not of sufficient size to rotate in all the positions {rot_dim}'

        t_left, seq, t_right = seq[..., :start_index], seq[..., start_index:end_index], seq[..., end_index:]
        
        seq = (seq * freq.cos() * scale) + (self.rotate_half(seq) * freq.sin() * scale)
        out = torch.cat((t_left, seq, t_right), dim = -1)
        
        return out.type(dtype)
    
  def rotate_half(self, inp : torch.Tensor) -> torch.Tensor:
      inp = rearrange(inp, '... (d r) -> ... d r', r = 2)
      x1, x2 = inp.unbind(dim = -1)
      inp = torch.stack((-x2, x1), dim = -1)
      return rearrange(inp, '... d r -> ... (d r)')
  