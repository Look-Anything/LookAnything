
from transformers.configuration_utils import PretrainedConfig


class AttendThingConfig(PretrainedConfig):
    model_type = "attend_thing"

    def __init__(
        self,
        num_query_tokens_per_head: int = 9,
        world_knowledge_heads=("gaze", "depth", "head"),
        use_structured_attention: bool = True,
        allow_gaze_attend_head: bool = False,
        share_queries: bool = False,
        decoder_grid_size: int = 16,
        decoder_dim: int = 512,
        decoder_depth: int = 2,
        decoder_num_heads: int = 8,
        gaze_heatmap_size: int = 64,
        depth_map_size: int = 64,
        head_mask_size: int = 64,
        lambda_lm: float = 1.0,
        lambda_gaze_heatmap: float = 1.0,
        lambda_head_mask: float = 0.1,
        lambda_depth: float = 0.05,
        depth_silog_lambda: float = 0.5,
        enable_query_localization: bool = False,
        lambda_point: float = 0.0,
        lambda_box: float = 0.0,
        lambda_gaze_direction: float = 0.0,
        lambda_lm_location: float = 1.0,
        gaze_direction_min_norm: float = 1e-3,
        enable_heatmap_vision_cross_attn: bool = False,
        heatmap_cross_attn_depth: int = 2,
        lambda_heatmap_coord: float = 0.0,
        heatmap_coord_temperature: float = 1.0,
        heatmap_coordinate_mode: str = "legacy",
        gaze_heatmap_loss_type: str = "kl_mse",
        heatmap_decoder_type: str = "mae",
        heatmap_conv_grid: int = 32,
        enable_heatmap_query_cross_attn: bool = False,
        heatmap_query_cross_attn_detach_head: bool = True,
        heatmap_vision_source: str = "last_hidden",
        point_loss_type: str = "l1",
        point_huber_delta: float = 0.05,
        enable_point_vision_cross_attn: bool = False,
        point_cross_attn_depth: int = 1,
        enable_vision_lora: bool = False,
        vision_lora_rank: int = 16,
        vision_lora_alpha: int = 32,
        backbone_name_or_path: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_query_tokens_per_head = int(num_query_tokens_per_head)
        if self.num_query_tokens_per_head < 1:
            raise ValueError(
                "num_query_tokens_per_head must be a positive int, got "
                f"{num_query_tokens_per_head!r}"
            )
        self.world_knowledge_heads = list(world_knowledge_heads)
        self.use_structured_attention = use_structured_attention
        self.allow_gaze_attend_head = bool(allow_gaze_attend_head)
        self.share_queries = bool(share_queries)

        self.decoder_grid_size = decoder_grid_size
        self.decoder_dim = decoder_dim
        self.decoder_depth = decoder_depth
        self.decoder_num_heads = decoder_num_heads

        self.gaze_heatmap_size = gaze_heatmap_size
        self.depth_map_size = depth_map_size
        self.head_mask_size = head_mask_size

        self.lambda_lm = lambda_lm
        self.lambda_gaze_heatmap = lambda_gaze_heatmap
        self.lambda_head_mask = lambda_head_mask
        self.lambda_depth = lambda_depth
        self.depth_silog_lambda = depth_silog_lambda

        self.enable_query_localization = bool(enable_query_localization)
        self.lambda_point = float(lambda_point)
        self.lambda_box = float(lambda_box)
        self.lambda_gaze_direction = float(lambda_gaze_direction)
        self.lambda_lm_location = float(lambda_lm_location)
        self.gaze_direction_min_norm = float(gaze_direction_min_norm)

        self.enable_heatmap_vision_cross_attn = bool(enable_heatmap_vision_cross_attn)
        self.heatmap_cross_attn_depth = int(heatmap_cross_attn_depth)
        self.lambda_heatmap_coord = float(lambda_heatmap_coord)
        self.heatmap_coord_temperature = float(heatmap_coord_temperature)
        coordinate_mode = str(heatmap_coordinate_mode).strip().lower()
        if coordinate_mode not in {"legacy", "gazelle"}:
            raise ValueError(
                "heatmap_coordinate_mode must be 'legacy' or 'gazelle', "
                f"got {heatmap_coordinate_mode!r}"
            )
        self.heatmap_coordinate_mode = coordinate_mode
        heatmap_loss_type = str(gaze_heatmap_loss_type).strip().lower()
        if heatmap_loss_type not in {"kl_mse", "bce"}:
            raise ValueError(
                f"gaze_heatmap_loss_type must be 'kl_mse' or 'bce', got {gaze_heatmap_loss_type!r}"
            )
        self.gaze_heatmap_loss_type = heatmap_loss_type
        decoder_type = str(heatmap_decoder_type).strip().lower()
        if decoder_type not in {"mae", "conv", "spatial"}:
            raise ValueError(
                "heatmap_decoder_type must be 'mae', 'conv', or 'spatial', "
                f"got {heatmap_decoder_type!r}"
            )
        self.heatmap_decoder_type = decoder_type
        self.heatmap_conv_grid = int(heatmap_conv_grid)
        self.enable_heatmap_query_cross_attn = bool(enable_heatmap_query_cross_attn)
        self.heatmap_query_cross_attn_detach_head = bool(
            heatmap_query_cross_attn_detach_head
        )
        vision_source = str(heatmap_vision_source).strip().lower()
        vision_source_aliases = {
            "vision_tower": "merger",
            "pooler": "merger",
            "image_embeds": "merger",
        }
        vision_source = vision_source_aliases.get(vision_source, vision_source)
        if vision_source not in {"last_hidden", "merger"}:
            raise ValueError(
                "heatmap_vision_source must be 'last_hidden' or 'merger' "
                "(alias: 'vision_tower'), "
                f"got {heatmap_vision_source!r}"
            )
        self.heatmap_vision_source = vision_source
        point_loss = str(point_loss_type).strip().lower()
        if point_loss not in {"l1", "l2", "l2_sq", "huber"}:
            raise ValueError(
                "point_loss_type must be 'l1', 'l2', 'l2_sq', or 'huber', "
                f"got {point_loss_type!r}"
            )
        self.point_loss_type = point_loss
        self.point_huber_delta = float(point_huber_delta)
        self.enable_point_vision_cross_attn = bool(enable_point_vision_cross_attn)
        self.point_cross_attn_depth = int(point_cross_attn_depth)

        self.enable_vision_lora = bool(enable_vision_lora)
        self.vision_lora_rank = int(vision_lora_rank)
        self.vision_lora_alpha = int(vision_lora_alpha)

        self.backbone_name_or_path = backbone_name_or_path

    @property
    def num_world_query_tokens(self) -> int:
        if self.share_queries:
            return self.num_query_tokens_per_head
        return len(self.world_knowledge_heads) * self.num_query_tokens_per_head


__all__ = ["AttendThingConfig"]
