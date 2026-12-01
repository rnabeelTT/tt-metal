# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""LTX-2.5 duration head: predicts a clip's natural length from the text connectors' outputs.

Port of upstream ``ltx_core.duration_head`` (used by ``ltx_pipelines.distilled`` when no frame count is
given). It is a few hundred thousand parameters -- a linear projection per modality, a one-query
attention pooler and a two-layer MLP -- so it runs on the host in float32; a device port would cost
more in dispatch than it computes. The weights ship as ``model_patches/ltx-2.5-duration-head-bf16``.
"""

from __future__ import annotations

import json

import torch
from safetensors import safe_open
from torch import nn

TEMPORAL_COMPRESSION = 8


class DurationHead(nn.Module):
    def __init__(self, video_dim=4096, audio_dim=2048, hidden=256, num_queries=1, num_heads=4, mlp_hidden=256):
        super().__init__()
        self.video_input_proj = nn.Linear(video_dim, hidden)
        self.video_modality_emb = nn.Parameter(torch.zeros(hidden))
        self.audio_input_proj = nn.Linear(audio_dim, hidden)
        self.audio_modality_emb = nn.Parameter(torch.zeros(hidden))
        self.query_tokens = nn.Parameter(torch.zeros(num_queries, hidden))
        self.cross_attn = nn.MultiheadAttention(hidden, num_heads, batch_first=True)
        self.mlp_hidden = nn.Linear(hidden * num_queries, mlp_hidden)
        self.mlp_out = nn.Linear(mlp_hidden, 1)

    @classmethod
    def from_checkpoint(cls, path: str) -> "DurationHead":
        with safe_open(path, "pt") as f:
            config = json.loads((f.metadata() or {}).get("config", "{}"))
            state = {k.removeprefix("duration_head."): f.get_tensor(k).float() for k in f.keys()}
        tcfg, hcfg = config.get("transformer", {}), config.get("duration_head", {})
        head = cls(
            video_dim=tcfg.get("cross_attention_dim", 4096),
            audio_dim=tcfg.get("audio_cross_attention_dim", 2048),
            hidden=hcfg.get("pooler_hidden_dim", 256),
            num_queries=hcfg.get("num_queries", 1),
            num_heads=hcfg.get("num_pooler_heads", 4),
            mlp_hidden=hcfg.get("mlp_hidden", 256),
        )
        # Upstream nests the pooler under ``attention_pooler``; this port flattens it.
        state = {k.replace("attention_pooler.", ""): v for k, v in state.items()}
        head.load_state_dict(state, strict=True)
        return head.eval()

    @torch.no_grad()
    def forward(self, video_tokens: torch.Tensor | None, audio_tokens: torch.Tensor | None) -> torch.Tensor:
        """Seconds, shape (B,). The MLP predicts log-seconds."""
        groups = []
        if video_tokens is not None:
            groups.append(self.video_input_proj(video_tokens.float()) + self.video_modality_emb)
        if audio_tokens is not None:
            groups.append(self.audio_input_proj(audio_tokens.float()) + self.audio_modality_emb)
        if not groups:
            raise ValueError("DurationHead needs video and/or audio connector tokens")
        tokens = torch.cat(groups, dim=1)
        queries = self.query_tokens.unsqueeze(0).expand(tokens.shape[0], -1, -1)
        pooled, _ = self.cross_attn(queries, tokens, tokens, need_weights=False)
        hidden = torch.nn.functional.gelu(self.mlp_hidden(pooled.reshape(pooled.shape[0], -1)), approximate="tanh")
        return self.mlp_out(hidden).squeeze(-1).exp()


def seconds_to_num_frames(seconds: float, *, fps: float, min_frames: int, max_frames: int) -> int:
    """Upstream ``seconds_to_clamped_num_frames``: clamp, floor onto the 8k+1 grid, snap up if under min."""
    raw = max(min_frames, min(round(seconds * fps), max_frames))
    frames = ((raw - 1) // TEMPORAL_COMPRESSION) * TEMPORAL_COMPRESSION + 1
    if frames < min_frames:
        frames = min(-(-(min_frames - 1) // TEMPORAL_COMPRESSION) * TEMPORAL_COMPRESSION + 1, max_frames)
    return frames
