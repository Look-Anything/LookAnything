
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sincos_1d(dim: int, pos: torch.Tensor) -> torch.Tensor:
    omega = torch.arange(dim // 2, dtype=torch.float32, device=pos.device) / (dim // 2)
    omega = 1.0 / (10000.0 ** omega)
    out = pos.float()[:, None] * omega[None, :]
    return torch.cat([out.sin(), out.cos()], dim=1)


def build_2d_sincos_pos_embed(dim: int, grid: int, device=None) -> torch.Tensor:
    assert dim % 4 == 0, "decoder_dim must be divisible by 4 for 2D sin-cos pos-embed"
    yy, xx = torch.meshgrid(
        torch.arange(grid, device=device), torch.arange(grid, device=device), indexing="ij"
    )
    emb_y = _sincos_1d(dim // 2, yy.reshape(-1))
    emb_x = _sincos_1d(dim // 2, xx.reshape(-1))
    return torch.cat([emb_y, emb_x], dim=1)


class _DecoderBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


class _CrossAttnBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int = 4,
        zero_init_output: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Linear(mlp_ratio * dim, dim)
        )
        if zero_init_output:
            nn.init.zeros_(self.proj.weight)
            if self.proj.bias is not None:
                nn.init.zeros_(self.proj.bias)
            last = self.mlp[-1]
            nn.init.zeros_(last.weight)
            if last.bias is not None:
                nn.init.zeros_(last.bias)

    def forward(
        self,
        query: torch.Tensor,
        vision: torch.Tensor,
        vision_mask: torch.Tensor | None = None,
        query_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, nq, d = query.shape
        nv = vision.shape[1]
        h = self.num_heads
        dh = d // h
        q_src = query if query_pos is None else query + query_pos
        q = self.q_proj(self.norm_q(q_src)).reshape(b, nq, h, dh).transpose(1, 2)
        kv = self.norm_kv(vision)
        k = self.k_proj(kv).reshape(b, nv, h, dh).transpose(1, 2)
        v = self.v_proj(kv).reshape(b, nv, h, dh).transpose(1, 2)
        attn_mask = None
        if vision_mask is not None:
            attn_mask = torch.zeros(
                (b, 1, 1, nv), dtype=q.dtype, device=q.device
            ).masked_fill(vision_mask[:, None, None, :], float("-inf"))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn = attn.transpose(1, 2).reshape(b, nq, d)
        query = query + self.proj(attn)
        query = query + self.mlp(self.norm2(query))
        return query


class MAEDecoder(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        decoder_dim: int,
        out_channels: int,
        grid: int,
        depth: int,
        num_heads: int,
        cross_attn_depth: int = 0,
    ):
        super().__init__()
        self.grid = grid
        self.out_channels = out_channels
        self.query_proj = nn.Linear(hidden_size, decoder_dim)
        self.query_type = nn.Embedding(1, decoder_dim)
        self.mask_token = nn.Embedding(1, decoder_dim)
        self.blocks = nn.ModuleList([_DecoderBlock(decoder_dim, num_heads) for _ in range(depth)])
        self.cross_blocks = nn.ModuleList(
            [_CrossAttnBlock(decoder_dim, num_heads) for _ in range(int(cross_attn_depth))]
        )
        if len(self.cross_blocks) > 0:
            self.vision_proj = nn.Linear(hidden_size, decoder_dim)
        self.norm = nn.LayerNorm(decoder_dim)
        self.head = nn.Linear(decoder_dim, out_channels)

    def forward(
        self,
        query_tokens: torch.Tensor,
        vision_tokens: torch.Tensor | None = None,
        vision_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, nq, _ = query_tokens.shape
        pos = build_2d_sincos_pos_embed(
            self.mask_token.embedding_dim, self.grid, device=query_tokens.device
        ).to(query_tokens.dtype).unsqueeze(0)
        q = self.query_proj(query_tokens) + self.query_type.weight.view(1, 1, -1)
        m = self.mask_token.weight.view(1, 1, -1).expand(b, self.grid * self.grid, -1) + pos
        x = torch.cat([q, m], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = x[:, nq:, :]
        if len(self.cross_blocks) > 0:
            if vision_tokens is None:
                if not self.training:
                    return self._project(x, b)
                vision_tokens = query_tokens.new_zeros(
                    b, 1, self.vision_proj.in_features
                )
                vision_mask = None
            vis = self.vision_proj(vision_tokens.to(dtype=q.dtype))
            for blk in self.cross_blocks:
                x = blk(x, vis, vision_mask)
        return self._project(x, b)

    def _project(self, x: torch.Tensor, b: int) -> torch.Tensor:
        x = self.norm(x)
        out = self.head(x)
        return out.transpose(1, 2).reshape(b, self.out_channels, self.grid, self.grid)


def _upsample(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.shape[-1] == size:
        return x
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


class ConvHeatmapDecoder(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        decoder_dim: int,
        conv_grid: int,
        heatmap_size: int,
        spatial_merge_size: int = 2,
        enable_query_cross_attn: bool = False,
        num_heads: int = 8,
        detach_head_kv: bool = True,
    ):
        super().__init__()
        self.conv_grid = int(conv_grid)
        self.heatmap_size = int(heatmap_size)
        self.spatial_merge_size = max(int(spatial_merge_size), 1)
        self.hidden_size = hidden_size
        self.detach_head_kv = bool(detach_head_kv)
        self.query_proj = nn.Linear(hidden_size, decoder_dim)
        self.vision_proj = nn.Linear(hidden_size, decoder_dim)
        self.film_gamma = nn.Linear(decoder_dim, decoder_dim)
        self.film_beta = nn.Linear(decoder_dim, decoder_dim)
        self.stem = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        if self.heatmap_size == self.conv_grid * 2:
            self.up = nn.ConvTranspose2d(decoder_dim, decoder_dim, kernel_size=2, stride=2)
        else:
            self.up = None
        self.out = nn.Conv2d(decoder_dim, 1, kernel_size=1, bias=False)
        if enable_query_cross_attn:
            self.gaze_kv_proj = nn.Linear(hidden_size, decoder_dim)
            self.head_kv_proj = nn.Linear(hidden_size, decoder_dim)
            self.query_cross_attn = _CrossAttnBlock(
                decoder_dim, num_heads, zero_init_output=True
            )
        else:
            self.gaze_kv_proj = None
            self.head_kv_proj = None
            self.query_cross_attn = None

    def forward(
        self,
        query_tokens: torch.Tensor,
        vision_tokens: torch.Tensor | None = None,
        vision_mask: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        head_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = query_tokens.shape[0]
        if vision_tokens is None:
            vision_tokens = query_tokens.new_zeros(b, 1, self.hidden_size)
            vision_mask = None
            image_grid_thw = None
        vis = self.vision_proj(vision_tokens.to(dtype=query_tokens.dtype))
        feat = self._tokens_to_grid(vis, vision_mask, image_grid_thw)
        cond = self.query_proj(query_tokens).mean(dim=1)
        gamma = self.film_gamma(cond)[:, :, None, None]
        beta = self.film_beta(cond)[:, :, None, None]
        feat = feat * (1.0 + gamma) + beta
        if self.query_cross_attn is not None:
            feat = self._query_cross_attend(feat, query_tokens, head_tokens)
        feat = self.stem(feat)
        if self.up is not None:
            feat = self.up(feat)
        logits = self.out(feat)
        return _upsample(logits, self.heatmap_size)

    def _query_cross_attend(
        self,
        feat: torch.Tensor,
        gaze_tokens: torch.Tensor,
        head_tokens: torch.Tensor | None,
    ) -> torch.Tensor:
        b, channels, height, width = feat.shape
        spatial = feat.flatten(2).transpose(1, 2)
        pos = build_2d_sincos_pos_embed(
            channels, height, device=spatial.device
        ).to(spatial.dtype)
        if head_tokens is None:
            head_tokens = gaze_tokens.new_zeros(gaze_tokens.shape)
        if self.detach_head_kv:
            head_tokens = head_tokens.detach()
        kv = torch.cat(
            [
                self.gaze_kv_proj(gaze_tokens.to(dtype=spatial.dtype)),
                self.head_kv_proj(head_tokens.to(dtype=spatial.dtype)),
            ],
            dim=1,
        )
        spatial = self.query_cross_attn(spatial, kv, query_pos=pos.unsqueeze(0))
        return spatial.transpose(1, 2).reshape(b, channels, height, width)

    def _tokens_to_grid(
        self,
        vision: torch.Tensor,
        vision_mask: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
    ) -> torch.Tensor:
        b, _, channels = vision.shape
        grid = self.conv_grid
        merge = self.spatial_merge_size
        maps = []
        for i in range(b):
            if vision_mask is not None:
                tokens = vision[i, ~vision_mask[i]]
            else:
                tokens = vision[i]
            if tokens.numel() == 0:
                tokens = vision[i, :1]
            feat = None
            if image_grid_thw is not None and i < image_grid_thw.shape[0]:
                t, h, w = (int(v) for v in image_grid_thw[i].tolist()[:3])
                gh = max(h // merge, 1)
                gw = max(w // merge, 1)
                t = max(t, 1)
                expected = t * gh * gw
                if tokens.shape[0] >= expected:
                    feat = tokens[:expected].reshape(t, gh, gw, channels).mean(dim=0)
            if feat is None:
                n_tok = int(tokens.shape[0])
                side = max(int(n_tok**0.5), 1)
                n_use = min(side * side, n_tok)
                side = max(int(n_use**0.5), 1)
                feat = tokens[: side * side].reshape(side, side, channels)
            sample = feat.permute(2, 0, 1).unsqueeze(0)
            if sample.shape[-2] != grid or sample.shape[-1] != grid:
                sample = F.interpolate(
                    sample, size=(grid, grid), mode="bilinear", align_corners=False
                )
            maps.append(sample)
        return torch.cat(maps, dim=0)


class SpatialCrossAttentionHeatmapDecoder(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        decoder_dim: int,
        grid: int,
        heatmap_size: int,
        depth: int,
        num_heads: int,
        spatial_merge_size: int = 2,
    ):
        super().__init__()
        self.grid = int(grid)
        self.heatmap_size = int(heatmap_size)
        self.spatial_merge_size = max(int(spatial_merge_size), 1)
        self.hidden_size = int(hidden_size)
        self.vision_proj = nn.Linear(hidden_size, decoder_dim)
        self.gaze_proj = nn.Linear(hidden_size, decoder_dim)
        self.cross_attn = _CrossAttnBlock(decoder_dim, num_heads)
        self.spatial_blocks = nn.ModuleList(
            [_DecoderBlock(decoder_dim, num_heads) for _ in range(int(depth))]
        )
        self.norm = nn.LayerNorm(decoder_dim)
        self.stem = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        if self.heatmap_size == self.grid * 2:
            self.up = nn.ConvTranspose2d(
                decoder_dim, decoder_dim, kernel_size=2, stride=2
            )
        else:
            self.up = None
        self.out = nn.Conv2d(decoder_dim, 1, kernel_size=1, bias=False)

    def forward(
        self,
        query_tokens: torch.Tensor,
        vision_tokens: torch.Tensor | None = None,
        vision_mask: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = query_tokens.shape[0]
        if vision_tokens is None:
            vision_tokens = query_tokens.new_zeros(b, 1, self.hidden_size)
            vision_mask = None
            image_grid_thw = None

        vision = self.vision_proj(
            vision_tokens.to(dtype=query_tokens.dtype)
        )
        feature_map = self._tokens_to_grid(
            vision, vision_mask, image_grid_thw
        )
        spatial = feature_map.flatten(2).transpose(1, 2)
        pos = build_2d_sincos_pos_embed(
            spatial.shape[-1], self.grid, device=spatial.device
        ).to(spatial.dtype)
        spatial = spatial + pos.unsqueeze(0)

        gaze = self.gaze_proj(query_tokens)
        spatial = self.cross_attn(spatial, gaze)
        for block in self.spatial_blocks:
            spatial = block(spatial)

        feature_map = self.norm(spatial).transpose(1, 2).reshape(
            b, -1, self.grid, self.grid
        )
        feature_map = self.stem(feature_map)
        if self.up is not None:
            feature_map = self.up(feature_map)
        return _upsample(self.out(feature_map), self.heatmap_size)

    def _tokens_to_grid(
        self,
        vision: torch.Tensor,
        vision_mask: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
    ) -> torch.Tensor:
        b, _, channels = vision.shape
        maps = []
        for i in range(b):
            tokens = (
                vision[i, ~vision_mask[i]]
                if vision_mask is not None
                else vision[i]
            )
            if tokens.numel() == 0:
                tokens = vision[i, :1]

            feature = None
            if image_grid_thw is not None and i < image_grid_thw.shape[0]:
                t, h, w = (
                    int(value)
                    for value in image_grid_thw[i].tolist()[:3]
                )
                gh = max(h // self.spatial_merge_size, 1)
                gw = max(w // self.spatial_merge_size, 1)
                t = max(t, 1)
                expected = t * gh * gw
                if tokens.shape[0] >= expected:
                    feature = tokens[:expected].reshape(
                        t, gh, gw, channels
                    ).mean(dim=0)
            if feature is None:
                n_tokens = int(tokens.shape[0])
                side = max(int(n_tokens**0.5), 1)
                feature = tokens[: side * side].reshape(
                    side, side, channels
                )

            sample = feature.permute(2, 0, 1).unsqueeze(0)
            if sample.shape[-2:] != (self.grid, self.grid):
                sample = F.interpolate(
                    sample,
                    size=(self.grid, self.grid),
                    mode="bilinear",
                    align_corners=False,
                )
            maps.append(sample)
        return torch.cat(maps, dim=0)


class GazeHeatmapHead(nn.Module):

    def __init__(
        self,
        hidden_size,
        decoder_dim,
        grid,
        depth,
        num_heads,
        heatmap_size,
        cross_attn_depth: int = 0,
        decoder_type: str = "mae",
        conv_grid: int = 32,
        spatial_merge_size: int = 2,
        enable_query_cross_attn: bool = False,
        detach_head_kv: bool = True,
    ):
        super().__init__()
        self.heatmap_size = heatmap_size
        self.decoder_type = str(decoder_type).strip().lower()
        if self.decoder_type == "conv":
            self.decoder = ConvHeatmapDecoder(
                hidden_size,
                decoder_dim,
                conv_grid=conv_grid,
                heatmap_size=heatmap_size,
                spatial_merge_size=spatial_merge_size,
                enable_query_cross_attn=bool(enable_query_cross_attn),
                num_heads=num_heads,
                detach_head_kv=bool(detach_head_kv),
            )
        elif self.decoder_type == "spatial":
            self.decoder = SpatialCrossAttentionHeatmapDecoder(
                hidden_size,
                decoder_dim,
                grid=conv_grid,
                heatmap_size=heatmap_size,
                depth=depth,
                num_heads=num_heads,
                spatial_merge_size=spatial_merge_size,
            )
        else:
            self.decoder = MAEDecoder(
                hidden_size,
                decoder_dim,
                1,
                grid,
                depth,
                num_heads,
                cross_attn_depth=cross_attn_depth,
            )

    def forward(
        self,
        tokens,
        vision_tokens: torch.Tensor | None = None,
        vision_mask: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        head_tokens: torch.Tensor | None = None,
    ):
        if self.decoder_type == "conv":
            logits = self.decoder(
                tokens,
                vision_tokens=vision_tokens,
                vision_mask=vision_mask,
                image_grid_thw=image_grid_thw,
                head_tokens=head_tokens,
            )
        elif self.decoder_type == "spatial":
            logits = self.decoder(
                tokens,
                vision_tokens=vision_tokens,
                vision_mask=vision_mask,
                image_grid_thw=image_grid_thw,
            )
        else:
            logits = self.decoder(
                tokens, vision_tokens=vision_tokens, vision_mask=vision_mask
            )
        return {
            "gaze_heatmap_logits": _upsample(logits, self.heatmap_size)
        }


class DepthHead(nn.Module):
    def __init__(self, hidden_size, decoder_dim, grid, depth, num_heads, depth_size):
        super().__init__()
        self.decoder = MAEDecoder(hidden_size, decoder_dim, 1, grid, depth, num_heads)
        self.depth_size = depth_size

    def forward(self, tokens):
        depth = F.softplus(_upsample(self.decoder(tokens), self.depth_size)) + 1e-6
        return {"depth": depth}


class HeadMaskHead(nn.Module):

    def __init__(self, hidden_size, decoder_dim, grid, depth, num_heads, mask_size):
        super().__init__()
        self.decoder = MAEDecoder(hidden_size, decoder_dim, 1, grid, depth, num_heads)
        self.mask_size = mask_size

    def forward(self, tokens):
        return {"head_mask_logits": _upsample(self.decoder(tokens), self.mask_size)}


class _QueryPoolMLP(nn.Module):

    def __init__(self, hidden_size: int, out_dim: int, mlp_hidden: int | None = None):
        super().__init__()
        width = mlp_hidden or hidden_size
        self.norm = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, width),
            nn.GELU(),
            nn.Linear(width, out_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        pooled = self.norm(tokens.float().mean(dim=1))
        return self.mlp(pooled)


class PointHead(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        enable_vision_cross_attn: bool = False,
        decoder_dim: int = 512,
        num_heads: int = 8,
        cross_attn_depth: int = 1,
        conv_grid: int = 32,
        spatial_merge_size: int = 2,
    ):
        super().__init__()
        self.proj = _QueryPoolMLP(hidden_size, 2)
        self.enable_vision_cross_attn = bool(enable_vision_cross_attn)
        self.hidden_size = int(hidden_size)
        self.conv_grid = int(conv_grid)
        self.spatial_merge_size = max(int(spatial_merge_size), 1)
        if self.enable_vision_cross_attn:
            self.q_proj = nn.Linear(hidden_size, decoder_dim)
            self.v_proj = nn.Linear(hidden_size, decoder_dim)
            self.out_proj = nn.Linear(decoder_dim, hidden_size)
            nn.init.zeros_(self.out_proj.weight)
            if self.out_proj.bias is not None:
                nn.init.zeros_(self.out_proj.bias)
            depth = max(int(cross_attn_depth), 1)
            self.cross_blocks = nn.ModuleList(
                [_CrossAttnBlock(decoder_dim, num_heads) for _ in range(depth)]
            )
        else:
            self.q_proj = None
            self.v_proj = None
            self.out_proj = None
            self.cross_blocks = None

    def forward(
        self,
        tokens: torch.Tensor,
        vision_tokens: torch.Tensor | None = None,
        vision_mask: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.cross_blocks is not None:
            tokens = self._vision_cross_attend(
                tokens, vision_tokens, vision_mask, image_grid_thw
            )
        return {"point": self.proj(tokens).sigmoid()}

    def _vision_cross_attend(
        self,
        gaze_tokens: torch.Tensor,
        vision_tokens: torch.Tensor | None,
        vision_mask: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
    ) -> torch.Tensor:
        b = gaze_tokens.shape[0]
        if vision_tokens is None:
            vision_tokens = gaze_tokens.new_zeros(b, 1, self.hidden_size)
            vision_mask = None
            image_grid_thw = None
        q = self.q_proj(gaze_tokens.to(dtype=self.q_proj.weight.dtype))
        vis = self.v_proj(vision_tokens.to(dtype=q.dtype))
        feat = self._tokens_to_grid(vis, vision_mask, image_grid_thw)
        kv = feat.flatten(2).transpose(1, 2)
        pos = build_2d_sincos_pos_embed(
            kv.shape[-1], self.conv_grid, device=kv.device
        ).to(kv.dtype)
        kv = kv + pos.unsqueeze(0)
        for block in self.cross_blocks:
            q = block(q, kv)
        return gaze_tokens + self.out_proj(q).to(dtype=gaze_tokens.dtype)

    def _tokens_to_grid(
        self,
        vision: torch.Tensor,
        vision_mask: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
    ) -> torch.Tensor:
        b, _, channels = vision.shape
        grid = self.conv_grid
        merge = self.spatial_merge_size
        maps = []
        for i in range(b):
            if vision_mask is not None:
                tokens = vision[i, ~vision_mask[i]]
            else:
                tokens = vision[i]
            if tokens.numel() == 0:
                tokens = vision[i, :1]
            feat = None
            if image_grid_thw is not None and i < image_grid_thw.shape[0]:
                t, h, w = (int(v) for v in image_grid_thw[i].tolist()[:3])
                gh = max(h // merge, 1)
                gw = max(w // merge, 1)
                t = max(t, 1)
                expected = t * gh * gw
                if tokens.shape[0] >= expected:
                    feat = tokens[:expected].reshape(t, gh, gw, channels).mean(dim=0)
            if feat is None:
                n_tok = int(tokens.shape[0])
                side = max(int(n_tok**0.5), 1)
                n_use = min(side * side, n_tok)
                side = max(int(n_use**0.5), 1)
                feat = tokens[: side * side].reshape(side, side, channels)
            sample = feat.permute(2, 0, 1).unsqueeze(0)
            if sample.shape[-2] != grid or sample.shape[-1] != grid:
                sample = F.interpolate(
                    sample, size=(grid, grid), mode="bilinear", align_corners=False
                )
            maps.append(sample)
        return torch.cat(maps, dim=0)


class BoxHead(nn.Module):

    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = _QueryPoolMLP(hidden_size, 4)

    def forward(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        raw = self.proj(tokens).sigmoid()
        x1 = torch.minimum(raw[:, 0], raw[:, 2])
        y1 = torch.minimum(raw[:, 1], raw[:, 3])
        x2 = torch.maximum(raw[:, 0], raw[:, 2])
        y2 = torch.maximum(raw[:, 1], raw[:, 3])
        return {"box": torch.stack([x1, y1, x2, y2], dim=-1)}


def _resize_heatmap_target(pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = F.interpolate(target, size=pred_logits.shape[-2:], mode="bilinear", align_corners=False)
    return target.float()


def _gaze_heatmap_loss_kl_mse(pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = _resize_heatmap_target(pred_logits, target).clamp_min(0.0)
    target_flat = target.flatten(1)
    target_mass = target_flat.sum(dim=1, keepdim=True)
    valid = target_mass.squeeze(1) > 1e-8

    pred_log_prob = F.log_softmax(pred_logits.float().flatten(1), dim=1)
    target_prob = target_flat / target_mass.clamp_min(1e-8)
    if valid.any():
        spatial_kl = F.kl_div(
            pred_log_prob[valid],
            target_prob[valid],
            reduction="batchmean",
        )
        normalizer = pred_log_prob.new_tensor(float(pred_log_prob.shape[1])).log()
        spatial_kl = spatial_kl / normalizer
    else:
        spatial_kl = pred_logits.sum() * 0.0

    shape_mse = F.mse_loss(pred_logits.float().sigmoid(), target)
    return spatial_kl + 0.1 * shape_mse


def _gaze_heatmap_loss_bce(pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = _resize_heatmap_target(pred_logits, target).clamp(0.0, 1.0)
    return F.binary_cross_entropy_with_logits(pred_logits.float(), target)


def gaze_heatmap_loss(
    pred_logits: torch.Tensor,
    target: torch.Tensor,
    loss_type: str = "kl_mse",
) -> torch.Tensor:
    kind = str(loss_type).strip().lower()
    if kind == "kl_mse":
        return _gaze_heatmap_loss_kl_mse(pred_logits, target)
    if kind == "bce":
        return _gaze_heatmap_loss_bce(pred_logits, target)
    raise ValueError(f"gaze_heatmap_loss_type must be 'kl_mse' or 'bce', got {loss_type!r}")


def heatmap_soft_argmax_xy(
    pred_logits: torch.Tensor,
    temperature: float = 1.0,
    coordinate_mode: str = "legacy",
) -> torch.Tensor:
    if pred_logits.ndim == 4:
        pred_logits = pred_logits[:, 0]
    logits = pred_logits.float()
    b, h, w = logits.shape
    tau = max(float(temperature), 1e-6)
    prob = torch.softmax(logits.reshape(b, -1) / tau, dim=1).reshape(b, h, w)
    mode = str(coordinate_mode).strip().lower()
    if mode == "legacy":
        xs = (torch.arange(w, device=logits.device, dtype=prob.dtype) + 0.5) / float(w)
        ys = (torch.arange(h, device=logits.device, dtype=prob.dtype) + 0.5) / float(h)
    elif mode == "gazelle":
        xs = torch.arange(w, device=logits.device, dtype=prob.dtype) / float(w)
        ys = torch.arange(h, device=logits.device, dtype=prob.dtype) / float(h)
    else:
        raise ValueError(
            "coordinate_mode must be 'legacy' or 'gazelle', "
            f"got {coordinate_mode!r}"
        )
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    exp_x = (prob * grid_x).flatten(1).sum(dim=1)
    exp_y = (prob * grid_y).flatten(1).sum(dim=1)
    return torch.stack([exp_x, exp_y], dim=-1)


def heatmap_coord_l2_loss(
    pred_logits: torch.Tensor,
    target_xy: torch.Tensor,
    valid: torch.Tensor | None = None,
    temperature: float = 1.0,
    coordinate_mode: str = "legacy",
) -> torch.Tensor:
    pred_xy = heatmap_soft_argmax_xy(
        pred_logits,
        temperature=temperature,
        coordinate_mode=coordinate_mode,
    )
    target_xy = target_xy.float()
    if valid is None:
        valid = torch.ones(pred_xy.shape[0], dtype=torch.bool, device=pred_xy.device)
    else:
        valid = valid.to(device=pred_xy.device, dtype=torch.bool).reshape(-1)
    if not valid.any():
        return pred_logits.sum() * 0.0
    return torch.sqrt(((pred_xy[valid] - target_xy[valid]) ** 2).sum(dim=-1) + 1e-12).mean()


def head_mask_loss(pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target = F.interpolate(target.float(), size=pred_logits.shape[-2:], mode="nearest")
    target = target.clamp(0.0, 1.0)
    bce = F.binary_cross_entropy_with_logits(pred_logits.float(), target)
    prob = pred_logits.float().sigmoid()
    reduce_dims = tuple(range(1, prob.ndim))
    intersection = (prob * target).sum(dim=reduce_dims)
    denominator = prob.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    return bce + dice


def depth_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    silog_lambda: float = 0.5,
) -> torch.Tensor:
    target = F.interpolate(target, size=pred.shape[-2:], mode="bilinear", align_corners=False)
    valid = target > 1e-6
    if mask is not None:
        valid &= F.interpolate(mask.float(), size=pred.shape[-2:], mode="nearest") > 0.5
    if not valid.any():
        return pred.sum() * 0.0
    diff = torch.log(pred.float().clamp_min(1e-6)[valid]) - torch.log(
        target.float().clamp_min(1e-6)[valid]
    )
    variance = diff.square().mean() - silog_lambda * diff.mean().square()
    return torch.sqrt(variance.clamp_min(1e-12))


def point_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    return point_coord_loss(pred, target, valid, loss_type="l1")


def point_coord_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor | None = None,
    loss_type: str = "l1",
    huber_delta: float = 0.05,
) -> torch.Tensor:
    pred = pred.float()
    target = target.float()
    if valid is None:
        valid = torch.ones(pred.shape[0], dtype=torch.bool, device=pred.device)
    else:
        valid = valid.to(device=pred.device, dtype=torch.bool).reshape(-1)
    if not valid.any():
        return pred.sum() * 0.0
    err = pred[valid] - target[valid]
    kind = str(loss_type).strip().lower()
    if kind == "l1":
        return err.abs().mean()
    dist = torch.sqrt((err ** 2).sum(dim=-1) + 1e-12)
    if kind == "l2":
        return dist.mean()
    if kind == "l2_sq":
        return (err ** 2).sum(dim=-1).mean()
    if kind == "huber":
        delta = max(float(huber_delta), 1e-6)
        quadratic = dist <= delta
        return torch.where(
            quadratic, 0.5 * dist * dist / delta, dist - 0.5 * delta
        ).mean()
    raise ValueError(
        "point_loss_type must be 'l1', 'l2', 'l2_sq', or 'huber', "
        f"got {loss_type!r}"
    )


def _box_iou_and_giou(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    px1, py1, px2, py2 = pred.unbind(-1)
    tx1, ty1, tx2, ty2 = target.unbind(-1)
    inter_x1 = torch.maximum(px1, tx1)
    inter_y1 = torch.maximum(py1, ty1)
    inter_x2 = torch.minimum(px2, tx2)
    inter_y2 = torch.minimum(py2, ty2)
    inter = (inter_x2 - inter_x1).clamp_min(0.0) * (inter_y2 - inter_y1).clamp_min(0.0)
    area_p = (px2 - px1).clamp_min(0.0) * (py2 - py1).clamp_min(0.0)
    area_t = (tx2 - tx1).clamp_min(0.0) * (ty2 - ty1).clamp_min(0.0)
    union = area_p + area_t - inter
    iou = inter / union.clamp_min(1e-8)

    enclose_x1 = torch.minimum(px1, tx1)
    enclose_y1 = torch.minimum(py1, ty1)
    enclose_x2 = torch.maximum(px2, tx2)
    enclose_y2 = torch.maximum(py2, ty2)
    enclose = (enclose_x2 - enclose_x1).clamp_min(0.0) * (enclose_y2 - enclose_y1).clamp_min(0.0)
    giou = iou - (enclose - union) / enclose.clamp_min(1e-8)
    return iou, giou


def box_l1_giou_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor | None = None,
) -> torch.Tensor:
    pred = pred.float()
    target = target.float()
    if valid is None:
        valid = torch.ones(pred.shape[0], dtype=torch.bool, device=pred.device)
    else:
        valid = valid.to(device=pred.device, dtype=torch.bool).reshape(-1)
    if not valid.any():
        return pred.sum() * 0.0
    p = pred[valid]
    t = target[valid]
    l1 = (p - t).abs().mean()
    _, giou = _box_iou_and_giou(p, t)
    return l1 + (1.0 - giou).mean()


def mask_centroid(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if mask.ndim == 4:
        mask = mask[:, 0]
    mask = mask.float().clamp_min(0.0)
    b, h, w = mask.shape
    mass = mask.flatten(1).sum(dim=1)
    valid = mass > 1e-6
    ys = torch.linspace(0.5 / h, 1.0 - 0.5 / h, h, device=mask.device, dtype=mask.dtype)
    xs = torch.linspace(0.5 / w, 1.0 - 0.5 / w, w, device=mask.device, dtype=mask.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    cx = (mask * grid_x).flatten(1).sum(dim=1) / mass.clamp_min(1e-6)
    cy = (mask * grid_y).flatten(1).sum(dim=1) / mass.clamp_min(1e-6)
    centroid = torch.stack([cx, cy], dim=-1)
    centroid = torch.where(valid[:, None], centroid, torch.zeros_like(centroid))
    return centroid, valid


def gaze_direction_loss(
    pred_target: torch.Tensor,
    gt_target: torch.Tensor,
    head_xy: torch.Tensor,
    valid: torch.Tensor | None = None,
    min_norm: float = 1e-3,
) -> torch.Tensor:
    pred_target = pred_target.float()
    gt_target = gt_target.float()
    head_xy = head_xy.float()
    if valid is None:
        valid = torch.ones(pred_target.shape[0], dtype=torch.bool, device=pred_target.device)
    else:
        valid = valid.to(device=pred_target.device, dtype=torch.bool).reshape(-1)
    d_pred = pred_target - head_xy
    d_gt = gt_target - head_xy
    gt_norm = d_gt.norm(dim=-1)
    valid = valid & (gt_norm >= min_norm)
    if not valid.any():
        return pred_target.sum() * 0.0
    d_pred = d_pred[valid]
    d_gt = d_gt[valid]
    d_pred = d_pred / d_pred.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    d_gt = d_gt / d_gt.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return (1.0 - (d_pred * d_gt).sum(dim=-1)).mean()


__all__ = [
    "MAEDecoder",
    "ConvHeatmapDecoder",
    "SpatialCrossAttentionHeatmapDecoder",
    "GazeHeatmapHead",
    "DepthHead",
    "HeadMaskHead",
    "PointHead",
    "BoxHead",
    "gaze_heatmap_loss",
    "heatmap_soft_argmax_xy",
    "heatmap_coord_l2_loss",
    "head_mask_loss",
    "depth_loss",
    "point_l1_loss",
    "point_coord_loss",
    "box_l1_giou_loss",
    "mask_centroid",
    "gaze_direction_loss",
    "build_2d_sincos_pos_embed",
]
