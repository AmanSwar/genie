import torch
import torch.nn as nn

from typing import Literal
from einops import rearrange , repeat , einsum

from genie.utils import default , Int

def sincos_1d(L, D, device, dtype):
    # 1d sinusoidal position encoding where element j of ith patch embedding is encoded as:
    # PE[i, 2j]   = sin(i / 10000^(2j/D))  # even indices
    # PE[i, 2j+1] = cos(i / 10000^(2j/D))  # odd indices

    assert D % 2 == 0, "Encoding dimension must be even"

    # position indices [L, 1] and dimension indices [1, D/2]
    pos = rearrange(torch.arange(L, device=device, dtype=dtype), 'l -> l 1')     # [L,1]
    i   = rearrange(torch.arange(D // 2, device=device, dtype=dtype), 'd -> 1 d')# [1,D/2]

    # angular frequencies: 1/10000^(2i/D) for each dimension
    div = torch.pow(torch.tensor(10000.0, device=device, dtype=dtype), (2*i)/D)

    # angles: pos * freq for each position-dimension pair
    angles = pos / div  # [L, D/2] (broadcasted together)
    pe = torch.zeros(L, D, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(angles)  # even indices
    pe[:, 1::2] = torch.cos(angles)  # odd indices
    return pe # [L, D]

def sincos_time(T, D, device, dtype):
    # temporal PE (1d sinusoidal PE across time)
    return sincos_1d(T, D, device, dtype)  # reuse the same 1D builder


def build_spatial_only_pe(frame_size, patch_size, embed_dim, device='cpu', dtype=torch.float32):
    # spatial positional encodings for a grid of patches in first 2/3 of embed dim (evenly into x and y axes)
    # last 1/3 for temporal PE padded with 0s
    H, W = frame_size
    Hp, Wp = H // patch_size, W // patch_size

    # split dimensions (ensure temporal even)
    temporal_dim = (embed_dim // 3) & ~1
    spatial_dims = embed_dim - temporal_dim

    # split spatial dims between x and y (ensure both even)
    spatial_x_dim = (spatial_dims // 2) & ~1
    spatial_y_dim = spatial_dims - spatial_x_dim

    assert spatial_x_dim % 2 == 0 and spatial_y_dim % 2 == 0 and temporal_dim % 2 == 0

    # 2d PE for x and y axes
    pe_x = sincos_1d(Wp, spatial_x_dim, device, dtype)  # [Wp, Dx]
    pe_y = sincos_1d(Hp, spatial_y_dim, device, dtype)  # [Hp, Dy]
    pe_x = repeat(pe_x, 'wp dx -> hp wp dx', hp=Hp) # [Hp, Wp, Dx]
    pe_y = repeat(pe_y, 'hp dy -> hp wp dy', wp=Wp) # [Hp, Wp, Dy]

    pe_spatial = torch.cat([
        pe_x,
        pe_y,
        torch.zeros(Hp, Wp, temporal_dim, device=device, dtype=dtype)  # zero temporal tail
    ], dim=-1)  # [Hp, Wp, E]

    pe_spatial = rearrange(pe_spatial, 'hp wp e -> 1 (hp wp) e')  # [1, P, E]
    return pe_spatial  # [1, P, E]


class PatchEmbedding(nn.Module):

  def __init__(
    self,
    frame_size : tuple[int , int] = (128,128),
    patch_size : int = 8,
    embed_dim : int = 128,
    
  ):

    super().__init__()

    self.frame_size = frame_size
    self.patch_size = patch_size
    self.embed_dim = embed_dim
    
    H , W = frame_size
    self.Hp , self.Wp = H // patch_size , W // patch_size

    self.num_patches = self.Hp * self.Wp

    base_split = (embed_dim // 3) & ~1
    remaining_dim = embed_dim - base_split
    self.spatial_x_dim = (remaining_dim // 2) & ~1
    self.spatial_y_dim = remaining_dim - self.spatial_x_dim
    self.temporal_dim = base_split

    pe_spatial = build_spatial_only_pe(self.frame_size, self.patch_size, self.embed_dim, device='cpu', dtype=torch.float32)  # [1,P,E]
    self.register_buffer("pos_spatial", pe_spatial, persistent=False)


    self.proj = nn.Conv2d(3 * self.patch_size * self.patch_size, self.embed_dim, 1) 

  def forward(self, frames):
        B, T, C, H, W = frames.shape
        # go from frames to patches
        x = rearrange(frames, 'b t c (hp p1) (wp p2) -> (b t) (c p1 p2) hp wp', p1=self.patch_size, p2=self.patch_size) # [(B*T), 3*p*p, Hp, Wp]
        x = self.proj(x) # [(B*T), E, Hp, Wp]
        x = rearrange(x, '(b t) e hp wp -> b t (hp wp) e', b=B, t=T) # [B, T, P, E]
        # add 2d spatial pos encoding (first 2/3 of embed dim)
        x = x + self.pos_spatial.to(dtype=x.dtype, device=x.device) # [B, T, P, E]
        return x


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
  