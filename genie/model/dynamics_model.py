import torch
import torch.nn as nn

from einops import repeat
import math

from genie.model.st_transformer import STTransformer
from genie.model.quantization import build_spatial_only_pe


class DynamicModel(nn.Module):


  def __init__(
    self,
    frame_size = (128,128),
    patch_size = 4,
    embed_dim = 128,
    num_heads = 8,
    hidden_dim = 128,
    num_blocks = 4,
    num_bins = 4,
    n_actions = 8,
    condition_dim = 3,
    latent_dim = 5
  ):


    super().__init__()
    H, W = frame_size
    codebook_size = num_bins**latent_dim

    self.latent_embed = nn.Linear(latent_dim, embed_dim)
    self.transformer = STTransformer(embed_dim, num_heads, hidden_dim, num_blocks, causal=True, conditioning_dim=conditioning_dim)
    self.output_mlp = nn.Linear(embed_dim, codebook_size)

    pe_spatial = build_spatial_only_pe((H, W), patch_size, embed_dim, device='cpu', dtype=torch.float32)  # [1,P,E]
    self.register_buffer("pos_spatial_dec", pe_spatial, persistent=False)

    self.mask_token = nn.Parameter(torch.randn(1, 1, 1, latent_dim) * 0.02)

  def forward(self, discrete_latents, training=True, conditioning=None, targets=None):
    # discrete_latents: [B, T, P, L]
    # targets: [B, T, P] indices
    # conditioning: [B, T, A]
    B, T, P, L = discrete_latents.shape

    # convert latents to float for embedding
    discrete_latents = discrete_latents.to(dtype=torch.float32)

    # apply MaskGIT random masking during training
    if training and self.training:
      # per-batch mask ratio in [0.5, 1.0)
      mask_ratio = 0.5 + torch.rand((), device=discrete_latents.device) * 0.5 
      mask_positions = (torch.rand(B, T, P, device=discrete_latents.device) < mask_ratio) # [B, T, P]

      # guarantee at least one unmasked temporal anchor per (B, P)
      # pick a random timestep for each (B,P) and force it to unmask
      anchor_idx = torch.randint(0, T, (B, P), device=discrete_latents.device)  # [B, P]
      mask_positions[torch.arange(B)[:, None], anchor_idx, torch.arange(P)[None, :]] = False # [B, T, P]

      # replace selected latents with mask tokens
      mask_token = repeat(self.mask_token.to(discrete_latents.device, discrete_latents.dtype), '1 1 1 L -> B T P L', B=B, T=T, P=P) # [B, T, P, L]
      discrete_latents = torch.where(mask_positions.unsqueeze(-1), mask_token, discrete_latents) # [B, T, P, L]
  else:
      mask_positions = None

    embeddings = self.latent_embed(discrete_latents)  # [B, T, P, E]

    # add spatial PE (affects only first 2/3 of dimensions)
    # STTransformer adds temporal PE to last 1/3 of dimensions
    embeddings = embeddings + self.pos_spatial_dec.to(embeddings.device, embeddings.dtype)
    transformed = self.transformer(embeddings, conditioning=conditioning)  # [B, T, P, E]

    # transform to logits for each token in codebook
    predicted_logits = self.output_mlp(transformed)  # [B, T, P, L^D]

    # compute masked cross-entropy loss
    loss = None
    if training and self.training:
      assert targets is not None, "target indices are needed for training"
      Ld = predicted_logits.shape[-1] # L^D
      logits_flat = predicted_logits.reshape(-1, Ld) # [(B*T*P), L^D]
      targets_flat = targets.reshape(-1) # [(B*T*P)]
      mask_flat = mask_positions.reshape(-1).to(torch.float32) # [(B*T*P)]
      loss_per = nn.functional.cross_entropy(logits_flat, targets_flat, reduction='none')  # [(B*T*P)]
      denom = mask_flat.sum().clamp_min(1.0)
      loss = (loss_per * mask_flat).sum() / denom

    return predicted_logits, mask_positions, loss  # logits, mask, optional loss

  

  