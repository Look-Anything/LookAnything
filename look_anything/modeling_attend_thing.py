
from __future__ import annotations

import os
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForImageTextToText

from .configuration_attend_thing import AttendThingConfig
from .heads import (
    BoxHead,
    DepthHead,
    GazeHeatmapHead,
    HeadMaskHead,
    PointHead,
    box_l1_giou_loss,
    depth_loss,
    gaze_direction_loss,
    gaze_heatmap_loss,
    heatmap_coord_l2_loss,
    head_mask_loss,
    mask_centroid,
    point_coord_loss,
)
from .lm_loss_fields import LM_LOSS_FIELD_NAMES, LM_LOSS_FIELD_TO_ID
from .vision_lora import (
    collect_vision_lora_state,
    inject_vision_lora,
    load_vision_lora_state,
    lora_state_from_model_state_dict,
    remap_backbone_state_without_lora,
    unfreeze_vision_lora,
    vision_has_lora,
)

NEG_INF = torch.finfo(torch.float32).min
_LOCATION_FIELD_IDS = {
    LM_LOSS_FIELD_TO_ID["gaze_source_location"],
    LM_LOSS_FIELD_TO_ID["gaze_target_location"],
}
_OTHER_VALUE_FIELD_ID = LM_LOSS_FIELD_TO_ID["other_value"]
_DIGIT_TOKEN_ID_MIN = 15
_DIGIT_TOKEN_ID_MAX = 24


def _auxiliary_component_names(enable_query_localization: bool) -> tuple[str, ...]:
    names = ("query_tokens", "gaze_head", "depth_head", "head_mask_head")
    if enable_query_localization:
        names = names + ("point_head", "box_head")
    return names


class AttendThingForGaze(nn.Module):

    def __init__(self, backbone: nn.Module, config: AttendThingConfig):
        super().__init__()
        self.backbone = backbone
        self.config = config
        self._vision_input_grad_hook = None

        bcfg = backbone.config
        tcfg = bcfg.text_config
        d = tcfg.hidden_size
        self.is_hybrid = getattr(tcfg, "layer_types", None) is not None
        self.deepstack_indexes = list(getattr(bcfg.vision_config, "deepstack_visual_indexes", []) or [])
        self.image_token_id = bcfg.image_token_id
        self.eos_token_id = getattr(tcfg, "eos_token_id", None)

        self.n_per = config.num_query_tokens_per_head
        self.head_names = list(config.world_knowledge_heads)
        self.share_queries = bool(getattr(config, "share_queries", False))
        if self.share_queries:
            self.n_query = self.n_per
        else:
            self.n_query = len(self.head_names) * self.n_per
        if bool(getattr(config, "allow_gaze_attend_head", False)):
            names = self.head_names
            if "gaze" in names and "head" in names and names.index("gaze") < names.index("head"):
                logging.warning(
                    "allow_gaze_attend_head=True but gaze precedes head in "
                    "world_knowledge_heads=%s; the causal mask still blocks Q_gaze→Q_head",
                    names,
                )
        if self.share_queries:
            logging.info(
                "share_queries=True: using %d shared query tokens for all heads %s",
                self.n_query, self.head_names,
            )

        self.query_tokens = nn.Embedding(self.n_query, d)
        nn.init.normal_(self.query_tokens.weight, std=0.02)

        dec_kw = dict(
            decoder_dim=config.decoder_dim, grid=config.decoder_grid_size,
            depth=config.decoder_depth, num_heads=config.decoder_num_heads,
        )
        heatmap_decoder_type = str(getattr(config, "heatmap_decoder_type", "mae")).lower()
        vision_cfg = getattr(bcfg, "vision_config", None)
        spatial_merge_size = int(getattr(vision_cfg, "spatial_merge_size", 2) or 2)
        self.gaze_head = GazeHeatmapHead(
            d,
            heatmap_size=config.gaze_heatmap_size,
            cross_attn_depth=(
                int(config.heatmap_cross_attn_depth)
                if config.enable_heatmap_vision_cross_attn and heatmap_decoder_type != "conv"
                else 0
            ),
            decoder_type=heatmap_decoder_type,
            conv_grid=int(getattr(config, "heatmap_conv_grid", 32)),
            spatial_merge_size=spatial_merge_size,
            enable_query_cross_attn=(
                heatmap_decoder_type == "conv"
                and bool(getattr(config, "enable_heatmap_query_cross_attn", False))
            ),
            detach_head_kv=bool(
                getattr(config, "heatmap_query_cross_attn_detach_head", True)
            ),
            **dec_kw,
        )
        self.depth_head = DepthHead(d, depth_size=config.depth_map_size, **dec_kw)
        self.head_mask_head = HeadMaskHead(d, mask_size=config.head_mask_size, **dec_kw)
        self.point_head = None
        self.box_head = None
        if config.enable_query_localization:
            self.point_head = PointHead(
                d,
                enable_vision_cross_attn=bool(
                    getattr(config, "enable_point_vision_cross_attn", False)
                ),
                decoder_dim=config.decoder_dim,
                num_heads=config.decoder_num_heads,
                cross_attn_depth=int(getattr(config, "point_cross_attn_depth", 1)),
                conv_grid=int(getattr(config, "heatmap_conv_grid", 32)),
                spatial_merge_size=spatial_merge_size,
            )
            self.box_head = BoxHead(d)

    @classmethod
    def from_pretrained(cls, backbone_name_or_path: str, dtype=torch.float32,
                        attn_implementation: str = "sdpa", **overrides):
        AutoConfig.from_pretrained(backbone_name_or_path)
        backbone = AutoModelForImageTextToText.from_pretrained(
            backbone_name_or_path, dtype=dtype, attn_implementation=attn_implementation
        )
        vision_config = backbone.model.visual.config
        vision_config._attn_implementation = "sdpa"
        backbone.config.vision_config._attn_implementation = "sdpa"
        config = AttendThingConfig(backbone_name_or_path=backbone_name_or_path, **overrides)
        return cls(backbone, config)

    def freeze_vision_tower(self):
        for parameter in self._inner.visual.parameters():
            parameter.requires_grad = False
        if self.config.enable_vision_lora:
            unfreeze_vision_lora(self._inner.visual)
        return self

    def ensure_vision_lora(self) -> int:
        if not self.config.enable_vision_lora:
            return 0
        if vision_has_lora(self._inner.visual):
            return 0
        return inject_vision_lora(
            self._inner.visual,
            rank=self.config.vision_lora_rank,
            alpha=self.config.vision_lora_alpha,
        )

    def enable_vision_input_require_grads(self) -> bool:
        if getattr(self, "_vision_input_grad_hook", None) is not None:
            return True
        visual = getattr(self._inner, "visual", None)
        if visual is None:
            return False

        def _require_grad(_module, _inputs, output):
            if (
                torch.is_grad_enabled()
                and isinstance(output, torch.Tensor)
                and output.is_floating_point()
                and not output.requires_grad
            ):
                output.requires_grad_(True)
            return output

        target = getattr(visual, "patch_embed", None)
        if target is None:
            return False
        self._vision_input_grad_hook = target.register_forward_hook(_require_grad)
        return True

    def disable_vision_input_require_grads(self):
        hook = getattr(self, "_vision_input_grad_hook", None)
        if hook is not None:
            hook.remove()
        self._vision_input_grad_hook = None
        return self

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        kwargs = dict(gradient_checkpointing_kwargs or {})
        kwargs.setdefault("use_reentrant", False)
        self.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=kwargs
        )
        if hasattr(self.backbone, "enable_input_require_grads"):
            self.backbone.enable_input_require_grads()
        if self.config.enable_vision_lora:
            self.enable_vision_input_require_grads()
        return self

    def gradient_checkpointing_disable(self):
        self.backbone.gradient_checkpointing_disable()
        self.disable_vision_input_require_grads()
        return self

    @property
    def is_gradient_checkpointing(self) -> bool:
        return bool(getattr(self.backbone, "is_gradient_checkpointing", False))

    def save_checkpoint(self, output_dir: str, state_dict=None):
        os.makedirs(output_dir, exist_ok=True)
        self.config.save_pretrained(output_dir)
        backbone_state = None
        auxiliary = self.auxiliary_state_dict()
        if state_dict is not None:
            raw_backbone = {
                name.removeprefix("backbone."): value
                for name, value in state_dict.items()
                if name.startswith("backbone.")
            }
            backbone_state, _ = remap_backbone_state_without_lora(raw_backbone)
            auxiliary = {}
            for component in _auxiliary_component_names(
                bool(self.config.enable_query_localization)
            ):
                module = getattr(self, component, None)
                if module is None:
                    continue
                prefix = f"{component}."
                auxiliary[component] = {
                    name.removeprefix(prefix): value
                    for name, value in state_dict.items()
                    if name.startswith(prefix)
                }
            lora_from_full = lora_state_from_model_state_dict(state_dict)
            if lora_from_full:
                auxiliary["vision_lora"] = lora_from_full
        else:
            raw_backbone = self.backbone.state_dict()
            backbone_state, _ = remap_backbone_state_without_lora(raw_backbone)
        self.backbone.save_pretrained(
            os.path.join(output_dir, "backbone"), state_dict=backbone_state
        )
        torch.save(
            auxiliary,
            os.path.join(output_dir, "attend_thing_aux.pt"),
        )

    def auxiliary_state_dict(self):
        state = {
            "query_tokens": self.query_tokens.state_dict(),
            "gaze_head": self.gaze_head.state_dict(),
            "depth_head": self.depth_head.state_dict(),
            "head_mask_head": self.head_mask_head.state_dict(),
        }
        if self.point_head is not None:
            state["point_head"] = self.point_head.state_dict()
        if self.box_head is not None:
            state["box_head"] = self.box_head.state_dict()
        if self.config.enable_vision_lora and vision_has_lora(self._inner.visual):
            state["vision_lora"] = collect_vision_lora_state(self._inner.visual)
        return state

    def load_auxiliary_state_dict(self, state_dict):
        self.query_tokens.load_state_dict(state_dict["query_tokens"])
        gaze_incompatible = self.gaze_head.load_state_dict(
            state_dict["gaze_head"], strict=False
        )
        if gaze_incompatible.missing_keys or gaze_incompatible.unexpected_keys:
            logging.warning(
                "gaze_head load_state_dict strict=False missing=%s unexpected=%s",
                list(gaze_incompatible.missing_keys)[:12],
                list(gaze_incompatible.unexpected_keys)[:12],
            )
        self.depth_head.load_state_dict(state_dict["depth_head"])
        self.head_mask_head.load_state_dict(state_dict["head_mask_head"])
        if self.point_head is not None and "point_head" in state_dict:
            point_incompatible = self.point_head.load_state_dict(
                state_dict["point_head"], strict=False
            )
            if point_incompatible.missing_keys or point_incompatible.unexpected_keys:
                logging.warning(
                    "point_head load_state_dict strict=False missing=%s unexpected=%s",
                    list(point_incompatible.missing_keys)[:12],
                    list(point_incompatible.unexpected_keys)[:12],
                )
        if self.box_head is not None and "box_head" in state_dict:
            self.box_head.load_state_dict(state_dict["box_head"])
        if self.config.enable_vision_lora:
            self.ensure_vision_lora()
            if "vision_lora" in state_dict:
                load_vision_lora_state(self._inner.visual, state_dict["vision_lora"])
        return self

    def load_checkpoint(self, checkpoint_dir: str):
        backbone_dir = os.path.join(checkpoint_dir, "backbone")
        auxiliary_path = os.path.join(checkpoint_dir, "attend_thing_aux.pt")
        if not os.path.isdir(backbone_dir) or not os.path.isfile(auxiliary_path):
            raise FileNotFoundError(f"invalid AttendThing checkpoint: {checkpoint_dir}")
        old_requires_grad = {
            name: parameter.requires_grad
            for name, parameter in self.backbone.named_parameters()
        }
        first_parameter = next(self.backbone.parameters())
        dtype = first_parameter.dtype
        device = first_parameter.device
        gradient_checkpointing = getattr(
            self.backbone, "is_gradient_checkpointing", False
        )
        self.disable_vision_input_require_grads()
        self.backbone = AutoModelForImageTextToText.from_pretrained(
            backbone_dir, dtype=dtype, attn_implementation="sdpa"
        ).to(device)
        self.backbone.model.visual.config._attn_implementation = "sdpa"
        self.backbone.config.vision_config._attn_implementation = "sdpa"
        if self.config.enable_vision_lora:
            self.ensure_vision_lora()
        for name, parameter in self.backbone.named_parameters():
            if name in old_requires_grad:
                parameter.requires_grad = old_requires_grad[name]
        if self.config.enable_vision_lora:
            self.freeze_vision_tower()
        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable()
            self.backbone.enable_input_require_grads()
            if self.config.enable_vision_lora:
                self.enable_vision_input_require_grads()
        auxiliary = torch.load(auxiliary_path, map_location="cpu", weights_only=True)
        return self.load_auxiliary_state_dict(auxiliary)

    @property
    def _inner(self):
        return self.backbone.model

    @property
    def _lm(self):
        return self.backbone.model.language_model

    def _gather_image_hidden(
        self,
        hidden: torch.Tensor,
        visual_pos_masks: torch.Tensor | None,
        prompt_len: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if visual_pos_masks is None or prompt_len <= 0:
            return None, None
        mask = visual_pos_masks[:, :prompt_len]
        if mask.ndim != 2:
            return None, None
        if not bool(mask.any()):
            return None, None
        image_h = hidden[:, :prompt_len]
        counts = mask.sum(dim=1)
        max_n = int(counts.max().item())
        if max_n <= 0:
            return None, None
        bsz, _, dim = image_h.shape
        packed = image_h.new_zeros(bsz, max_n, dim)
        pad_mask = torch.ones(bsz, max_n, dtype=torch.bool, device=hidden.device)
        for i in range(bsz):
            tokens = image_h[i, mask[i]]
            n = int(tokens.shape[0])
            if n == 0:
                continue
            packed[i, :n] = tokens
            pad_mask[i, :n] = False
        fully_padded = pad_mask.all(dim=1)
        if bool(fully_padded.any()):
            pad_mask[fully_padded, 0] = False
        return packed, pad_mask

    def _prepare(self, input_ids, pixel_values, image_grid_thw, answer_input_ids):
        inner = self._inner
        embed = inner.get_input_embeddings()
        prompt_embeds = embed(input_ids)

        prompt_image_mask = None
        deepstack = None
        if pixel_values is not None:
            feats = inner.get_image_features(pixel_values, image_grid_thw)
            image_embeds = torch.cat(feats.pooler_output, dim=0).to(prompt_embeds.device, prompt_embeds.dtype)
            image_mask, _ = inner.get_placeholder_mask(
                input_ids, inputs_embeds=prompt_embeds, image_features=image_embeds
            )
            prompt_embeds = prompt_embeds.masked_scatter(image_mask, image_embeds)
            prompt_image_mask = image_mask[..., 0]
            if self.deepstack_indexes:
                deepstack = list(feats.deepstack_features)

        b = prompt_embeds.shape[0]
        query_embeds = self.query_tokens.weight.reshape(1, self.n_query, -1).expand(b, -1, -1).to(prompt_embeds.dtype)

        parts = [prompt_embeds, query_embeds]
        if answer_input_ids is not None:
            parts.append(embed(answer_input_ids))
        inputs_embeds = torch.cat(parts, dim=1)

        pad_id = self.eos_token_id or 0
        query_ids = torch.full((b, self.n_query), pad_id, dtype=input_ids.dtype, device=input_ids.device)
        id_parts = [input_ids, query_ids]
        mm_parts = [(input_ids == self.image_token_id).int(), torch.zeros_like(query_ids)]
        vp_parts = None
        if prompt_image_mask is not None:
            vp_parts = [prompt_image_mask, torch.zeros((b, self.n_query), dtype=torch.bool, device=input_ids.device)]
        if answer_input_ids is not None:
            id_parts.append(answer_input_ids)
            mm_parts.append(torch.zeros_like(answer_input_ids))
            if vp_parts is not None:
                vp_parts.append(torch.zeros_like(answer_input_ids, dtype=torch.bool))

        input_ids_full = torch.cat(id_parts, dim=1)
        mm_full = torch.cat(mm_parts, dim=1)
        visual_pos_masks = torch.cat(vp_parts, dim=1) if vp_parts is not None else None
        return inputs_embeds, input_ids_full, mm_full, input_ids.shape[1], visual_pos_masks, deepstack

    def _structured_and_causal_mask(self, attention_mask, prompt_len, seq_len, dtype, device):
        b = attention_mask.shape[0]
        causal = torch.triu(torch.full((seq_len, seq_len), NEG_INF, dtype=torch.float32, device=device), diagonal=1)
        mask = causal.unsqueeze(0).unsqueeze(0).expand(b, 1, -1, -1).clone()
        if self.config.use_structured_attention and not self.share_queries:
            allow_gaze_to_head = bool(
                getattr(self.config, "allow_gaze_attend_head", False)
            )
            for i, src_name in enumerate(self.head_names):
                qi0 = prompt_len + i * self.n_per
                for j, dst_name in enumerate(self.head_names):
                    if i == j:
                        continue
                    if allow_gaze_to_head and src_name == "gaze" and dst_name == "head":
                        continue
                    qj0 = prompt_len + j * self.n_per
                    mask[:, :, qi0:qi0 + self.n_per, qj0:qj0 + self.n_per] = NEG_INF
        pad = (attention_mask == 0)
        mask = mask.masked_fill(pad[:, None, None, :], NEG_INF)
        return mask.to(dtype)

    def _run_backbone(self, inputs_embeds, position_ids, full_mask, attn_2d, visual_pos_masks, deepstack):
        lm = self._lm
        if self.is_hybrid:
            linear_mask = None if bool((attn_2d == 1).all()) else attn_2d
            hidden = inputs_embeds
            pos_emb = lm.rotary_emb(hidden, position_ids)
            for i, layer in enumerate(lm.layers[: lm.config.num_hidden_layers]):
                m = linear_mask if lm.config.layer_types[i] == "linear_attention" else full_mask
                hidden = layer(hidden, position_embeddings=pos_emb, attention_mask=m,
                               position_ids=None, past_key_values=None, use_cache=False)
            return lm.norm(hidden)
        kw = {}
        if self.deepstack_indexes and deepstack is not None:
            kw = dict(visual_pos_masks=visual_pos_masks, deepstack_visual_embeds=deepstack)
        out = lm(inputs_embeds=inputs_embeds, attention_mask=full_mask,
                 position_ids=position_ids, use_cache=False, **kw)
        return out.last_hidden_state

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        answer_input_ids: torch.LongTensor | None = None,
        answer_attention_mask: torch.Tensor | None = None,
        answer_loss_type_ids: torch.LongTensor | None = None,
        lm_valid: torch.Tensor | None = None,
        gaze_heatmap: torch.Tensor | None = None,
        gaze_heatmap_valid: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        head_mask_valid: torch.Tensor | None = None,
        depth_map: torch.Tensor | None = None,
        depth_mask: torch.Tensor | None = None,
        target_point: torch.Tensor | None = None,
        point_valid: torch.Tensor | None = None,
        target_box: torch.Tensor | None = None,
        box_valid: torch.Tensor | None = None,
        downweight_location_digits: torch.Tensor | None = None,
        return_predictions: bool = False,
        compute_auxiliary: bool | None = None,
        compute_gaze_heatmap: bool = True,
        compute_lm_loss: bool = True,
        auxiliary_heads: tuple[str, ...] | None = None,
    ):
        if auxiliary_heads is None:
            selected_heads = {"heatmap", "depth", "head_mask", "point", "box"}
        else:
            selected_heads = set(auxiliary_heads)
            unknown = selected_heads - {"heatmap", "depth", "head_mask", "point", "box"}
            if unknown:
                raise ValueError(f"Unknown auxiliary heads: {sorted(unknown)}")
        cfg = self.config
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        inputs_embeds, input_ids_full, mm_full, prompt_len, visual_pos_masks, deepstack = self._prepare(
            input_ids, pixel_values, image_grid_thw, answer_input_ids
        )
        seq_len = inputs_embeds.shape[1]
        b = input_ids.shape[0]

        query_attn = torch.ones((b, self.n_query), dtype=attention_mask.dtype, device=device)
        parts = [attention_mask, query_attn]
        if answer_input_ids is not None:
            am = answer_attention_mask if answer_attention_mask is not None else torch.ones_like(answer_input_ids)
            parts.append(am)
        full_attn_2d = torch.cat(parts, dim=1)

        position_ids, _ = self._inner.get_rope_index(
            input_ids_full, mm_token_type_ids=mm_full,
            image_grid_thw=image_grid_thw, attention_mask=full_attn_2d,
        )
        full_mask = self._structured_and_causal_mask(full_attn_2d, prompt_len, seq_len, inputs_embeds.dtype, device)

        hidden = self._run_backbone(inputs_embeds, position_ids, full_mask, full_attn_2d, visual_pos_masks, deepstack)

        outputs, raw_losses = {}, {}
        q_hidden = hidden[:, prompt_len:prompt_len + self.n_query].float()
        if self.share_queries:
            groups = {name: q_hidden for name in self.head_names}
        else:
            groups = {name: q_hidden[:, k * self.n_per:(k + 1) * self.n_per]
                      for k, name in enumerate(self.head_names)}

        if compute_auxiliary is None:
            compute_auxiliary = (
                self.training
                or return_predictions
                or any(
                    target is not None
                    for target in (
                        gaze_heatmap,
                        depth_map,
                        head_mask,
                        target_point,
                        target_box,
                    )
                )
            )

        vision_tokens = None
        vision_mask = None
        heatmap_vision_tokens = None
        heatmap_vision_mask = None
        heatmap_decoder_type = str(
            getattr(cfg, "heatmap_decoder_type", "mae")
        ).lower()
        use_vision_grid_heatmap = heatmap_decoder_type in {
            "conv",
            "spatial",
        }
        need_point_vision = bool(
            "point" in selected_heads
            and cfg.enable_query_localization
            and self.point_head is not None
            and getattr(cfg, "enable_point_vision_cross_attn", False)
        )
        need_heatmap_vision = bool(
            "heatmap" in selected_heads
            and compute_gaze_heatmap
            and (cfg.enable_heatmap_vision_cross_attn or use_vision_grid_heatmap)
        )
        heatmap_vision_source = str(
            getattr(cfg, "heatmap_vision_source", "last_hidden")
        ).lower()
        if heatmap_vision_source in {"vision_tower", "pooler", "image_embeds"}:
            heatmap_vision_source = "merger"
        if compute_auxiliary and "gaze" in groups and (
            need_heatmap_vision or need_point_vision
        ):
            need_last_hidden = need_point_vision or (
                need_heatmap_vision and heatmap_vision_source != "merger"
            )
            need_merger = need_heatmap_vision and heatmap_vision_source == "merger"
            if need_last_hidden:
                vision_tokens, vision_mask = self._gather_image_hidden(
                    hidden, visual_pos_masks, prompt_len
                )
            if need_merger:
                heatmap_vision_tokens, heatmap_vision_mask = (
                    self._gather_image_hidden(
                        inputs_embeds, visual_pos_masks, prompt_len
                    )
                )
            else:
                heatmap_vision_tokens, heatmap_vision_mask = (
                    vision_tokens,
                    vision_mask,
                )

        if compute_auxiliary and compute_gaze_heatmap and "heatmap" in selected_heads and "gaze" in groups:
            gaze_head_tokens = None if self.share_queries else groups.get("head")
            g = self.gaze_head(
                groups["gaze"],
                vision_tokens=heatmap_vision_tokens,
                vision_mask=heatmap_vision_mask,
                image_grid_thw=image_grid_thw,
                head_tokens=gaze_head_tokens,
            )
            outputs.update(g)
            if gaze_heatmap is not None:
                valid = (
                    torch.ones(b, dtype=torch.bool, device=device)
                    if gaze_heatmap_valid is None
                    else gaze_heatmap_valid.to(device=device, dtype=torch.bool).reshape(-1)
                )
                raw_losses["gaze_heatmap"] = (
                    gaze_heatmap_loss(
                        g["gaze_heatmap_logits"][valid],
                        gaze_heatmap.float()[valid],
                        loss_type=getattr(cfg, "gaze_heatmap_loss_type", "kl_mse"),
                    )
                    if valid.any()
                    else g["gaze_heatmap_logits"].sum() * 0.0
                )
            if cfg.lambda_heatmap_coord > 0 and target_point is not None:
                raw_losses["heatmap_coord"] = heatmap_coord_l2_loss(
                    g["gaze_heatmap_logits"],
                    target_point.float(),
                    valid=point_valid,
                    temperature=cfg.heatmap_coord_temperature,
                    coordinate_mode=getattr(
                        cfg, "heatmap_coordinate_mode", "legacy"
                    ),
                )
        if compute_auxiliary and "depth" in selected_heads and "depth" in groups:
            dout = self.depth_head(groups["depth"])
            outputs.update(dout)
            if depth_map is not None:
                raw_losses["depth"] = depth_loss(
                    dout["depth"], depth_map.float(), depth_mask, cfg.depth_silog_lambda
                )
        if compute_auxiliary and "head_mask" in selected_heads and "head" in groups:
            hout = self.head_mask_head(groups["head"])
            outputs.update(hout)
            if head_mask is not None:
                valid = (
                    torch.ones(b, dtype=torch.bool, device=device)
                    if head_mask_valid is None
                    else head_mask_valid.to(device=device, dtype=torch.bool).reshape(-1)
                )
                raw_losses["head_mask"] = (
                    head_mask_loss(
                        hout["head_mask_logits"][valid], head_mask.float()[valid]
                    )
                    if valid.any()
                    else hout["head_mask_logits"].sum() * 0.0
                )

        if (
            compute_auxiliary
            and cfg.enable_query_localization
            and "gaze" in groups
            and self.point_head is not None
            and self.box_head is not None
            and ("point" in selected_heads or "box" in selected_heads)
        ):
            if "point" in selected_heads:
                pout = self.point_head(
                    groups["gaze"],
                    vision_tokens=vision_tokens,
                    vision_mask=vision_mask,
                    image_grid_thw=image_grid_thw,
                )
                outputs.update(pout)
                if target_point is not None:
                    raw_losses["point"] = point_coord_loss(
                        pout["point"],
                        target_point.float(),
                        point_valid,
                        loss_type=getattr(cfg, "point_loss_type", "l1"),
                        huber_delta=getattr(cfg, "point_huber_delta", 0.05),
                    )
            if "box" in selected_heads:
                bout = self.box_head(groups["gaze"])
                outputs.update(bout)
                if target_box is not None:
                    raw_losses["box"] = box_l1_giou_loss(
                        bout["box"], target_box.float(), box_valid
                    )
            if (
                "point" in selected_heads and "box" in selected_heads
                and cfg.lambda_gaze_direction > 0 and head_mask is not None
            ):
                head_xy, head_centroid_valid = mask_centroid(head_mask.float())
                if head_mask_valid is not None:
                    head_centroid_valid = head_centroid_valid & head_mask_valid.to(
                        device=device, dtype=torch.bool
                    ).reshape(-1)
                pred_target = pout["point"]
                gt_target = torch.zeros_like(pred_target)
                dir_valid = torch.zeros(b, dtype=torch.bool, device=device)
                if target_point is not None:
                    pv = (
                        torch.ones(b, dtype=torch.bool, device=device)
                        if point_valid is None
                        else point_valid.to(device=device, dtype=torch.bool).reshape(-1)
                    )
                    gt_target = torch.where(pv[:, None], target_point.float(), gt_target)
                    dir_valid = dir_valid | pv
                    pred_target = torch.where(pv[:, None], pout["point"], pred_target)
                if target_box is not None:
                    bv = (
                        torch.ones(b, dtype=torch.bool, device=device)
                        if box_valid is None
                        else box_valid.to(device=device, dtype=torch.bool).reshape(-1)
                    )
                    box_center = (
                        target_box.float()[:, 0:2] + target_box.float()[:, 2:4]
                    ) * 0.5
                    pred_box_center = (
                        bout["box"][:, 0:2] + bout["box"][:, 2:4]
                    ) * 0.5
                    use_box = bv & ~dir_valid
                    gt_target = torch.where(use_box[:, None], box_center, gt_target)
                    pred_target = torch.where(
                        use_box[:, None], pred_box_center, pred_target
                    )
                    dir_valid = dir_valid | bv
                dir_valid = dir_valid & head_centroid_valid
                raw_losses["gaze_direction"] = gaze_direction_loss(
                    pred_target,
                    gt_target,
                    head_xy,
                    valid=dir_valid,
                    min_norm=cfg.gaze_direction_min_norm,
                )

        lm_logits = None
        lm_field_loss_sums = None
        lm_field_token_counts = None
        if answer_input_ids is not None and compute_lm_loss:
            ans_len = answer_input_ids.shape[1]
            ans_hidden = hidden[:, seq_len - ans_len - 1: seq_len - 1, :]
            lm_logits = self.backbone.lm_head(ans_hidden)
            ans_labels = answer_input_ids.clone()
            if answer_attention_mask is not None:
                ans_labels = ans_labels.masked_fill(answer_attention_mask == 0, -100)
            token_losses = F.cross_entropy(
                lm_logits.float().transpose(1, 2),
                ans_labels,
                ignore_index=-100,
                reduction="none",
            )
            valid_tokens = ans_labels.ne(-100)
            if lm_valid is not None:
                valid_rows = lm_valid.to(
                    device=valid_tokens.device, dtype=torch.bool
                ).reshape(-1)
                if valid_rows.numel() != valid_tokens.shape[0]:
                    raise ValueError(
                        "lm_valid must have one value per batch row: "
                        f"{valid_rows.shape} != ({valid_tokens.shape[0]},)"
                    )
                valid_tokens = valid_tokens & valid_rows[:, None]
            token_weights = torch.ones_like(token_losses)
            if answer_loss_type_ids is not None:
                if answer_loss_type_ids.shape != ans_labels.shape:
                    raise ValueError(
                        "answer_loss_type_ids must match answer_input_ids: "
                        f"{answer_loss_type_ids.shape} != {ans_labels.shape}"
                    )
                field_ids = answer_loss_type_ids.to(device=token_losses.device)
                loc_scale = float(cfg.lambda_lm_location)
                if loc_scale != 1.0:
                    location_mask = torch.zeros_like(valid_tokens)
                    for field_id in _LOCATION_FIELD_IDS:
                        location_mask |= field_ids.eq(field_id)
                    if downweight_location_digits is not None:
                        digit_rows = downweight_location_digits.to(
                            device=token_losses.device, dtype=torch.bool
                        ).reshape(-1)
                        digit_token = (
                            ans_labels.ge(_DIGIT_TOKEN_ID_MIN)
                            & ans_labels.le(_DIGIT_TOKEN_ID_MAX)
                        )
                        location_mask |= (
                            digit_rows[:, None]
                            & field_ids.eq(_OTHER_VALUE_FIELD_ID)
                            & digit_token
                        )
                    token_weights = torch.where(
                        location_mask,
                        token_weights.new_full((), loc_scale),
                        token_weights,
                    )
                field_sums = []
                field_counts = []
                for field_id in range(len(LM_LOSS_FIELD_NAMES)):
                    selected = valid_tokens & field_ids.eq(field_id)
                    field_sums.append(token_losses[selected].sum())
                    field_counts.append(selected.sum())
                lm_field_loss_sums = torch.stack(field_sums).detach()
                lm_field_token_counts = torch.stack(field_counts).detach()
            weighted = token_losses * token_weights
            denom = token_weights[valid_tokens].sum().clamp_min(1e-8)
            raw_losses["lm"] = weighted[valid_tokens].sum() / denom

        weights = {
            "lm": cfg.lambda_lm,
            "gaze_heatmap": cfg.lambda_gaze_heatmap,
            "heatmap_coord": cfg.lambda_heatmap_coord,
            "depth": cfg.lambda_depth,
            "head_mask": cfg.lambda_head_mask,
            "point": cfg.lambda_point,
            "box": cfg.lambda_box,
            "gaze_direction": cfg.lambda_gaze_direction,
        }
        losses = {name: weights[name] * value for name, value in raw_losses.items()}
        total = sum(losses.values()) if losses else None
        result = {
            "loss": total,
            "losses": losses,
            "raw_losses": raw_losses,
            "lm_field_loss_sums": lm_field_loss_sums,
            "lm_field_token_counts": lm_field_token_counts,
            "last_hidden_state": hidden,
        }
        if return_predictions:
            result["predictions"] = outputs
            result["logits"] = lm_logits
        return result

    @torch.no_grad()
    def generate_answer(self, input_ids, attention_mask=None, pixel_values=None,
                        image_grid_thw=None, max_new_tokens: int = 32, eos_token_id=None,
                        use_cache: bool = True):
        self.eval()
        eos = eos_token_id if eos_token_id is not None else self.eos_token_id
        if not use_cache or self.is_hybrid:
            return self._generate_answer_uncached(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos,
            )

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        inputs_embeds, input_ids_full, mm_full, prompt_len, visual_pos_masks, deepstack = self._prepare(
            input_ids, pixel_values, image_grid_thw, answer_input_ids=None
        )
        b, seq_len = input_ids_full.shape
        query_attn = torch.ones(
            (b, self.n_query), dtype=attention_mask.dtype, device=input_ids.device
        )
        prefill_attn_2d = torch.cat([attention_mask, query_attn], dim=1)
        position_ids, _ = self._inner.get_rope_index(
            input_ids_full,
            mm_token_type_ids=mm_full,
            image_grid_thw=image_grid_thw,
            attention_mask=prefill_attn_2d,
        )
        prefill_mask = self._structured_and_causal_mask(
            prefill_attn_2d,
            prompt_len,
            seq_len,
            inputs_embeds.dtype,
            input_ids.device,
        )
        deepstack_kwargs = {}
        if self.deepstack_indexes and deepstack is not None:
            deepstack_kwargs = {
                "visual_pos_masks": visual_pos_masks,
                "deepstack_visual_embeds": deepstack,
            }
        lm_out = self._lm(
            inputs_embeds=inputs_embeds,
            attention_mask=prefill_mask,
            position_ids=position_ids,
            use_cache=True,
            **deepstack_kwargs,
        )
        cache = lm_out.past_key_values
        next_logits = self.backbone.lm_head(lm_out.last_hidden_state[:, -1, :])
        last_position = position_ids[:, :, -1:]

        generated = []
        finished = torch.zeros(b, dtype=torch.bool, device=input_ids.device)
        for step in range(max_new_tokens):
            next_tok = next_logits.argmax(-1, keepdim=True)
            if eos is not None:
                next_tok = torch.where(
                    finished[:, None],
                    torch.full_like(next_tok, eos),
                    next_tok,
                )
                finished |= next_tok.squeeze(1).eq(eos)
            generated.append(next_tok)
            if eos is not None and bool(finished.all()):
                break
            if step + 1 == max_new_tokens:
                break

            decode_attention = torch.cat(
                [
                    prefill_attn_2d,
                    torch.ones(
                        (b, step + 1),
                        dtype=prefill_attn_2d.dtype,
                        device=prefill_attn_2d.device,
                    ),
                ],
                dim=1,
            )
            token_embeds = self._inner.get_input_embeddings()(next_tok)
            decode_out = self._lm(
                inputs_embeds=token_embeds,
                attention_mask=decode_attention,
                position_ids=last_position + step + 1,
                past_key_values=cache,
                use_cache=True,
            )
            cache = decode_out.past_key_values
            next_logits = self.backbone.lm_head(
                decode_out.last_hidden_state[:, -1, :]
            )

        if not generated:
            return torch.empty((b, 0), dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat(generated, dim=1)

    @torch.no_grad()
    def _generate_answer_uncached(
        self,
        input_ids,
        attention_mask=None,
        pixel_values=None,
        image_grid_thw=None,
        max_new_tokens: int = 32,
        eos_token_id=None,
    ):
        generated = None
        for _ in range(max_new_tokens):
            out = self.forward(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values,
                               image_grid_thw=image_grid_thw, answer_input_ids=generated,
                               compute_auxiliary=False, compute_lm_loss=False)
            logits = self.backbone.lm_head(out["last_hidden_state"])
            next_tok = logits[:, -1, :].argmax(-1, keepdim=True)
            generated = next_tok if generated is None else torch.cat([generated, next_tok], dim=1)
            if eos_token_id is not None and bool((next_tok == eos_token_id).all()):
                break
        return generated


__all__ = ["AttendThingForGaze"]
