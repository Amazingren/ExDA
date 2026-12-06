"""ExDA: Rethinking Expressivity and Degradation-Awareness in Attention for
All-in-One Blind Image Restoration (ICLR 2026).

ExDA keeps a Restormer-style U-shaped backbone and changes only the channel-wise
attention (see `Attention`):

* Nonlinear value transform -- a lightweight conv/GELU branch on the value path
  turns attention from a pure selector into a selector-transformer (Sec. 3.2).
* Global spatial token (GST) -- content-adaptive global maps are concatenated to
  Q/K/V as explicit global slots and re-injected through a learnable residual
  scale (Sec. 3.3, Eq. 2-3).

Note: parameter/attribute names are kept identical to the training code so that
released checkpoints load with `strict=True`.
"""
import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super().__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class FeedForward(nn.Module):
    """Gated-Dconv Feed-Forward Network (GDFN)."""

    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


class Attention(nn.Module):
    """Channel-wise attention with a nonlinear value path and global spatial tokens."""

    def __init__(self, dim, num_heads, bias, num_tokens=1, gst_stride=2, value_reduction=2):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

        # Nonlinear value transform: V' = V + phi(V)
        r = value_reduction
        self.v_proj = nn.Sequential(
            nn.Conv2d(dim, dim // r, kernel_size=1),
            nn.Conv2d(dim // r, dim // r, kernel_size=3, padding=1, groups=dim // r),
            nn.GELU(),
            nn.Conv2d(dim // r, dim, kernel_size=1),
        )

        # Global spatial tokens: K per head, predicted on a stride-s pooled feature map
        self.K = num_tokens
        self.gst_stride = gst_stride
        self.gst_proj = nn.Conv2d(dim, num_heads * self.K, 1, bias=False)
        self.gst_scale = nn.Parameter(torch.tensor(0.1))  # alpha in Eq. 3

    def _make_gst_maps(self, x):
        """Return per-head global maps G of shape [B, head, K, H, W], softmax-normalized over space."""
        B, C, H, W = x.shape
        s = self.gst_stride
        xp = F.avg_pool2d(x, kernel_size=s, stride=s)
        g = self.gst_proj(xp)                                   # [B, head*K, Hp, Wp]
        Hp, Wp = g.shape[-2:]
        g = g.view(B, self.num_heads, self.K, -1)
        g = torch.softmax(g, dim=-1)
        g = g.view(B, self.num_heads, self.K, Hp, Wp)
        g = F.interpolate(g.flatten(2, 3), size=(H, W), mode='bilinear', align_corners=False)
        return g.view(B, self.num_heads, self.K, H, W)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        v = v + self.v_proj(v)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        # [Q*, K*, V*] = [Q ⊕ G, K ⊕ G, V' ⊕ G]  (Eq. 2)
        G = self._make_gst_maps(x).view(b, self.num_heads, self.K, -1)
        q = torch.cat([q, G], dim=2)
        k = torch.cat([k, G], dim=2)
        v = torch.cat([v, G], dim=2)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v

        # Output = Attn[:, :, :C] + alpha * Attn[:, :, C:]  (Eq. 3)
        C_per_head = c // self.num_heads
        out = out[:, :, :C_per_head, :] + self.gst_scale * out[:, :, C_per_head:, :]

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        return self.project_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super().__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


class OverlapPatchEmbed(nn.Module):
    """Overlapped image patch embedding with a 3x3 conv."""

    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class ExDA(nn.Module):
    """ExDA restoration network. Defaults correspond to ExDA-Base (22.42M params)."""

    def __init__(self,
                 inp_channels=3,
                 out_channels=3,
                 dim=48,
                 num_blocks=(4, 6, 6, 8),
                 num_refinement_blocks=4,
                 heads=(1, 2, 4, 8),
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',  # or 'BiasFree'
                 ):
        super().__init__()

        def blocks(level_dim, num_heads, n):
            return nn.Sequential(*[
                TransformerBlock(dim=level_dim, num_heads=num_heads, ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type)
                for _ in range(n)
            ])

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        # Encoder
        self.encoder_level1 = blocks(dim, heads[0], num_blocks[0])
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = blocks(int(dim * 2 ** 1), heads[1], num_blocks[1])
        self.down2_3 = Downsample(int(dim * 2 ** 1))
        self.encoder_level3 = blocks(int(dim * 2 ** 2), heads[2], num_blocks[2])
        self.down3_4 = Downsample(int(dim * 2 ** 2))
        self.latent = blocks(int(dim * 2 ** 3), heads[3], num_blocks[3])

        # Decoder
        self.up4_3 = Upsample(int(dim * 2 ** 2))
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2 ** 1) + int(dim * 2 ** 2), int(dim * 2 ** 2), kernel_size=1,
                                            bias=bias)
        self.reduce_dim_level3 = nn.Conv2d(int(dim * 2 ** 3), int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.decoder_level3 = blocks(int(dim * 2 ** 2), heads[2], num_blocks[2])

        self.up3_2 = Upsample(int(dim * 2 ** 2))
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.decoder_level2 = blocks(int(dim * 2 ** 1), heads[1], num_blocks[1])

        self.up2_1 = Upsample(int(dim * 2 ** 1))
        self.decoder_level1 = blocks(int(dim * 2 ** 1), heads[0], num_blocks[0])

        self.refinement = blocks(int(dim * 2 ** 1), heads[0], num_refinement_blocks)
        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed(inp_img)                      # [B, C, H, W]
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)                   # [B, 2C, H/2, W/2]
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)                   # [B, 4C, H/4, W/4]
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)                   # [B, 8C, H/8, W/8]
        latent = self.latent(inp_enc_level4)
        latent = self.reduce_dim_level3(latent)                         # [B, 4C, H/8, W/8]

        inp_dec_level3 = self.up4_3(latent)                             # [B, 2C, H/4, W/4]
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)                     # [B, 2C, H/2, W/2]
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)                     # [B, C, H, W]
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)  # [B, 2C, H, W]
        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        out_dec_level1 = self.refinement(out_dec_level1)
        return self.output(out_dec_level1) + inp_img
