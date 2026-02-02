"""
Tokenizer module for the Genie model.
It uses C-ViViT backone but with ST-Transformer
as mentioned in the paper - Section 2.1 , Video Tokenizer

"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from genie.model.st_transformer import STTransformer
from genie.model.model_utils import PatchEmbedding
from genei.model.quantization import FiniteScalarQuantizer


class ViViTEncoder(nn.Module):
  def __init__(
    self,
    frame_size : tuple[int , int] = (128,128),
    patch_size : int = 8,
    embed_dim : int = 128,
    num_heads : int = 8,
    hidden_dim : int = 256,
    num_blocks : int = 4,
    latent_dim : int = 5    
  ):

    super().__init__()
    self.patch_embedding = PatchEmbedding(frame_size, patch_size, embed_dim)
    self.st_transformer = STTransformer(embed_dim, num_heads, hidden_dim, num_blocks)
    
    self.latent_head = nn.Sequential(
      nn.LayerNorm(embed_dim),
      nn.Linear(embed_dim, latent_dim)
    )

  def forward(self, frames):
    # frames : [B , T , C , H , W]

    x = self.patch_embedding(frames) # [B, T, P, E]
    x = self.st_transformer(x) # [B, T, P, E]
    x = self.latent_head(x) # [B, T, P, L]
    return x


class PixedShuffleFrame(nn.Module):
  # conv2d -> pixels

  def __init__(
    self,
    embed_dim : int,
    patch_size : int = 8,
    channels : int = 3,
    H : int = 128,
    W : int = 128
    
  ):

    super().__init__()

    self.patch_size = patch_size
    self.Hp, self.Wp = H // patch_size, W // patch_size
    self.to_pixels = nn.Conv2d(embed_dim, channels * (patch_size ** 2), kernel_size=1)

  def forward(self, x):
    # x : [B , T , P , E]
    B , T , P , E = x.shape

    x = rearrange(x, 'b t (hp wp) e -> (b t) e hp wp' , hp=self.Hp, wp=self.Wp)

    x = self.to_pixels(x) # [B , T , C * patch_size * patch_size]
    x = rearrange(x, '(b t) (c p1 p2) hp wp -> b t c (hp p1) (wp p2)', C=self.channels, p1=self.patch_size, p2=self.patch_size)
    return x


class ViViTDecoder(nn.Module):
  
  def __init__(
    self,
    frame_size : (128 , 128),
    patch_size : int = 8,
    embed_dim : int = 128,
    num_heads : int = 8,
    hidden_dim : int = 256,
    num_blocks : int = 4,
    latent_dim : int = 5    
  ):

    super().__init__()

    H, W = frame_size
    self.patch_size = patch_size
    self.Hp, self.Wp = H // patch_size, W // patch_size
    self.num_patches = self.Hp * self.Wp

    self.latent_embed = nn.Linear(latent_dim, embed_dim)
    self.st_transformer = STTransformer(embed_dim, num_heads, hidden_dim, num_blocks)
    self.frame_head = PixedShuffleFrame(embed_dim, patch_size, channels=3, H=H, W=W)
    
    # first 2/3 spatial PE (temporal is last 1/3)
    pe_spatial_dec = build_spatial_only_pe((H, W), self.patch_size, embed_dim, device='cpu', dtype=torch.float32)  # [1,P,E]
    self.register_buffer("pos_spatial_dec", pe_spatial_dec, persistent=False)

  def forward(
    self,
    latents,
    
  ):

    embed = self.latent_embed(latents) # [B, T, P, E]
    embed = embed + self.pos_spatial_dec.to(dtype=embed.dtype, device=embed.device) # [B, T, P, E]
    
    embed = self.st_transformer(embed , casual=True) # [B, T, P, E]
    frames = self.frame_head(embed) # [B, T, C, H, W]
    return frames



class STViViT(nn.Module):
  

  def __init__(
    self,
    frame_size : (128 , 128),
    patch_size : int = 8,
    embed_dim : int = 128,
    num_heads : int = 8,
    hidden_dim : int = 256,
    num_blocks : int = 4,
    latent_dim : int = 5    
  ):

    super().__init__()

    self.encoder = ViViTEncoder(frame_size, patch_size, embed_dim, num_heads, hidden_dim, num_blocks, latent_dim)
    self.decoder = ViViTDecoder(frame_size, patch_size, embed_dim, num_heads, hidden_dim, num_blocks, latent_dim)
    self.quantizer = FiniteScalarQuantizer(latent_dim, num_bins=4)

  def forward(
    self,
    frames,
    return_latents=False
  ):

    latents = self.encoder(frames) # [B, T, P, L]
    quantized_latents = self.quantizer(latents) # [B, T, P, L]
    x_hat = self.decoder(quantized_latents) # [B, T, C, H, W]
    
    recon_loss = torch.nn.functional.smooth_l1_loss(x_hat, frames)

    if return_latents:
      return x_hat, latents, recon_loss
    return x_hat, recon_loss  

  def tokenize(self , frames):

    embedding = self.encoder(frames)
    quantized_z = self.quantizer(embedding)
    indices = self.quantizer.get_indices_from_latents(quantized_z , dim=-1)
    return indices

  def detokenize(self , quantized_z):
    x_hat = self.decoder(quantized_z)
    return x_hat