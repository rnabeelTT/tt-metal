# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""LTX-2.5 distilled two-stage audio-video pipeline.

Separate from the 2.3 distilled pipeline so split-checkpoint wiring and Gemma-4 stay
out of the 2.3 path. Reuses the distilled schedules, ``generate`` and the traced resident path.

Known gaps (not required for distilled T2V):
- Video VAE: prefer ``*-video-vae-conv-bf16``; until HF access lands we fall back to the 2.3
  monolith conv VAE (arch-identical). ``diffusion_decoder`` decodes with the DiffVAE instead.
- Keyframes abs-pos / DFR / duration head / I2V CRF — out of scope for distilled T2V.
"""

from __future__ import annotations

import collections
import json
import os

from loguru import logger
from safetensors import safe_open

import ttnn

from ...encoders.gemma3.encoder_pair import GemmaTokenizerEncoderPair
from ...encoders.gemma4.encoder_pair import Gemma4TokenizerEncoderPair
from ...models.vae.diffvae_ltx import DiffVAEDecoder, DiffVAEOptions
from ...models.vae.diffvae_ltx import decoder_config as diffvae_config
from ...utils import cache as cache_module
from ...utils.ltx import (
    LTX25_AUDIO_VAE,
    LTX25_DISTILLED_TRANSFORMER,
    LTX25_DURATION_HEAD,
    LTX25_SPATIAL_UPSAMPLER,
    LTX25_TEXT_ENCODER,
    LTX25_VIDEO_VAE_CONV_DEFAULT,
    default_ltx25_path,
    default_ltx25_video_vae,
    ltx25_text_encoder_is_stale,
)
from .pipeline_ltx_distilled import (
    ANCESTRAL_NOISE_SEED_OFFSET,
    ANCESTRAL_S2_NOISE_SEED_OFFSET,
    LTXDistilledPipeline,
    _env_on,
)


def _install_residency_debug() -> None:
    """Debug (LTX_DEBUG_RESIDENCY=1): log every top-level module load / eviction with its first weight's address."""
    from ...layers.module import Module

    depth = {"n": 0}

    def addr(module):
        for _, param in module.named_parameters():
            data = getattr(param, "_data", None)
            if data is not None:
                try:
                    return hex(ttnn.get_device_tensors(data)[0].buffer_address())
                except Exception:  # noqa: BLE001
                    return "?"
        for _, child in module.named_children():
            a = addr(child)
            if a:
                return a
        return None

    def wrap(name):
        orig = getattr(Module, name)

        def inner(self, *a, **k):
            depth["n"] += 1
            try:
                return orig(self, *a, **k)
            finally:
                depth["n"] -= 1
                if depth["n"] == 0:
                    logger.info(f"RESIDENCY {name} {type(self).__name__}#{id(self) & 0xFFFFFF:06x} first={addr(self)}")

        setattr(Module, name, inner)

    for name in ("deallocate_weights", "load", "load_from_host", "load_torch_state_dict"):
        wrap(name)


if os.environ.get("LTX_DEBUG_RESIDENCY") == "1":
    _install_residency_debug()

# Image-conditioning codec round-trip CRF for 2.5 (2.3 uses 33).
LTX25_IMAGE_CRF = int(os.environ.get("LTX25_IMAGE_CRF", "18"))


def _default_gemma3_path() -> str:
    """Local Gemma-3 snapshot for the LTX25_TEXT_STACK=gemma3 A/B, same lookup as the 2.3 tests."""
    import glob

    cands = glob.glob(
        os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-3-12b-it-qat-q4_0-unquantized/snapshots/*/")
    )
    assert cands, "no local Gemma-3 snapshot; set LTX25_GEMMA3_PATH"
    return cands[0].rstrip("/")


def _vae_header_config(path: str) -> dict:
    with open(path, "rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_size))
    return json.loads(header.get("__metadata__", {}).get("config", "{}")).get("vae", {})


def _ancestral_noise_seed(trace_key: str | None, seed: int, use_ancestral_sampler: bool) -> int | None:
    """Ancestral Euler noise seed for this denoise pass, or ``None`` for plain Euler.

    Upstream ``ltx_pipelines.distilled`` (since 1.4.0) samples both stages of a 2.5+ checkpoint with ancestral
    Euler, stage 1 at seed + 10000 and stage 2 at seed + 20000. Stage 2 follows it under LTX25_S2_ANCESTRAL=1
    (read per call; the server's default profile sets it), else plain Euler as in earlier releases.
    """
    if not use_ancestral_sampler:
        return None
    if trace_key == "s1":
        return seed + ANCESTRAL_NOISE_SEED_OFFSET
    if trace_key == "s2" and _env_on("LTX25_S2_ANCESTRAL"):
        return seed + ANCESTRAL_S2_NOISE_SEED_OFFSET
    return None


class LTX25DistilledPipeline(LTXDistilledPipeline):
    """Distilled 2-stage AV pipeline for LTX-2.5 split checkpoints + Gemma-4."""

    HAS_UPSAMPLER = True

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        parallel_config,
        ccl_manager,
        *,
        video_vae_path: str | None = None,
        audio_vae_path: str | None = None,
        upsampler_path: str | None = None,
        diffvae_path: str | None = None,
        use_ancestral_sampler: bool = True,
        diffusion_decoder: bool = False,
        diffvae_options: DiffVAEOptions | None = None,
        **kwargs,
    ):
        # Set before ``super().__init__``: the config read and module construction run during base
        # construction and read these paths.
        self._ltx25_video_vae_path = video_vae_path
        self._ltx25_audio_vae_path = audio_vae_path
        self._ltx25_upsampler_path = upsampler_path
        self._ltx25_diffvae_path = diffvae_path
        self._diffusion_decoder = diffusion_decoder
        self._diffvae_options = diffvae_options
        # Stage-1 ancestral Euler for 2.5+ (upstream ``should_use_ancestral_sampler``); stage 2 stays
        # deterministic. Override False only for A/B against the plain Euler path.
        self.use_ancestral_sampler = use_ancestral_sampler
        super().__init__(mesh_device, parallel_config, ccl_manager, **kwargs)

    @staticmethod
    def _load_conditioning_image(image_path: str, height: int, width: int, crf: int = LTX25_IMAGE_CRF):
        # Upstream's _PARAMS_SINCE_VERSION has no 2.5 row, so 2.5 inherits the 2.4 conditioning CRF (18).
        return LTXDistilledPipeline._load_conditioning_image(image_path, height, width, crf=crf)

    def _denoise_no_guidance(self, v_embeds, a_embeds, *, trace_key: str | None = None, seed: int = 10, **kwargs):
        noise_seed = _ancestral_noise_seed(trace_key, seed, self.use_ancestral_sampler)
        return super()._denoise_no_guidance(
            v_embeds,
            a_embeds,
            trace_key=trace_key,
            seed=seed,
            ancestral=noise_seed is not None,
            ancestral_noise_seed=noise_seed,
            **kwargs,
        )

    def _make_gemma_encoder_pair(self, gemma_path: str | None):
        # LTX25_TEXT_STACK=gemma3 runs the whole 2.3 text stack (Gemma-3 plus the 2.3 monolith's
        # projection and connectors) under an otherwise untouched 2.5 pipeline, isolating the text path.
        if os.environ.get("LTX25_TEXT_STACK") == "gemma3":
            gemma3_path = os.environ.get("LTX25_GEMMA3_PATH") or _default_gemma3_path()
            gemma3_ckpt = os.environ.get("LTX25_GEMMA3_CHECKPOINT") or os.path.expanduser(
                "~/.cache/ltx-checkpoints/ltx-2.3-22b-distilled-1.1.safetensors"
            )
            logger.warning(f"LTX25_TEXT_STACK=gemma3: text path from {gemma3_path} + {gemma3_ckpt}")
            return GemmaTokenizerEncoderPair(
                gemma3_path,
                mesh_device=self.mesh_device,
                ccl_manager=self.vae_ccl_manager,
                parallel_config=self.encoder_parallel_config,
                checkpoint_name=gemma3_ckpt,
                mode=self.mode,
                dynamic_load=self.dynamic_load,
            )

        assert gemma_path is not None, "LTX-2.5 requires the packed Gemma-4 text-encoder path"
        assert self.checkpoint_name is not None, "LTX-2.5 requires the distilled transformer path"
        return Gemma4TokenizerEncoderPair(
            gemma_path,
            mesh_device=self.mesh_device,
            ccl_manager=self.vae_ccl_manager,
            parallel_config=self.encoder_parallel_config,
            transformer_checkpoint=self.checkpoint_name,
            mode=self.mode,
            dynamic_load=self.dynamic_load,
        )

    def _load_config_from_checkpoint(self) -> None:
        """Transformer config from the split transformer file; conv-VAE config from the video VAE.

        The 2.5 transformer file carries no ``vae`` block, so the base read leaves the VAE unset.
        The conv file also supplies the VAE encoder and the latent statistics the upsampler
        brackets with, whichever decoder runs.
        """
        super()._load_config_from_checkpoint()
        video_vae = self._ltx25_video_vae_path
        vae_cfg = _vae_header_config(video_vae)
        if not vae_cfg.get("decoder_blocks"):
            raise RuntimeError(
                f"Video VAE at {video_vae!r} has no conv decoder_blocks (DiffVAE / wrong file). "
                "Use ltx-2.5-video-vae-conv-bf16 or a 2.3 monolith."
            )
        self._vae_checkpoint_path = video_vae
        self._vae_decoder_blocks = vae_cfg.get("decoder_blocks", [])
        self._vae_encoder_blocks = vae_cfg.get("encoder_blocks", [])
        self._vae_causal = vae_cfg.get("causal_decoder", False)
        self._vae_base_channels = vae_cfg.get("decoder_base_channels", 128)
        self._vae_patch_size = vae_cfg.get("patch_size", 4)
        self._vae_in_channels = vae_cfg.get("in_channels", 3)
        self._vae_latent_channels = vae_cfg.get("latent_channels", 128)
        self._vae_norm_layer = vae_cfg.get("norm_layer", "pixel_norm")
        self._vae_latent_log_var = vae_cfg.get("latent_log_var", "uniform")
        self._vae_spatial_padding_mode = vae_cfg.get("spatial_padding_mode", "zeros")
        logger.info(f"LTX-2.5 conv VAE config from {video_vae}: {len(self._vae_decoder_blocks)} decoder blocks")

    def _upsampler_checkpoint_path(self) -> str:
        return self._ltx25_upsampler_path

    def _audio_checkpoint_path(self) -> str:
        return self._ltx25_audio_vae_path

    def _instantiate_modules(self, extra_variants, *, audio_only: bool = False) -> None:
        super()._instantiate_modules(extra_variants, audio_only=audio_only)
        if not audio_only:
            from ...layers.module import mark_offload_dedup

            # The DiT and the text path are ~95% of the host-offload RAM and replicate cleanly (TT_DIT_DEBUG_OFFLOAD).
            for state in self.transformer_states:
                mark_offload_dedup(state.model)
        # Both decoders are kept: the DiffVAE (upstream's recipe) decodes what fits its memory budget on
        # this mesh, the conv decoder (per shape, see _ensure_shape) the rest. _vae_decoder_nf tracks the conv one.
        self._conv_vae_decoder = self.vae_decoder
        self._diffvae = None
        if audio_only or not self._diffusion_decoder:
            return
        options = self._diffvae_options or DiffVAEOptions()
        self._diffvae = self.vae_decoder = DiffVAEDecoder(
            diffvae_config(self._ltx25_diffvae_path),
            mesh_device=self.mesh_device,
            ccl_manager=self.vae_ccl_manager,
            options=options,
        )
        logger.info(f"VAE config: DiffVAE diffusion decoder {options}")
        if self._init_num_frames and self._init_height and self._init_width:
            # Construction-time warmup decodes the create-time shape; pick its decoder now.
            self._select_decoder(self._init_num_frames, self._init_height, self._init_width)

    def _ensure_vae_decoder_frames(self, num_frames: int) -> None:
        if self._diffusion_decoder:
            return
        super()._ensure_vae_decoder_frames(num_frames)
        self._conv_vae_decoder = self.vae_decoder

    def _select_decoder(self, num_frames: int, height: int, width: int) -> None:
        """DiffVAE (upstream's decoder) when the clip fits its budget on this mesh, else the conv decoder.

        ``LTX25_DIFFVAE_MAX_VOLUME`` is width*height*frames; the default is the largest volume validated on a
        QuietBox 2 (1280x704x121). Above it the DiffVAE's stage 5 does not fit beside the decode activations.
        """
        if self._diffvae is None:
            return
        budget = int(os.environ.get("LTX25_DIFFVAE_MAX_VOLUME", str(1280 * 704 * 121)))
        use_diff = width * height * num_frames <= budget
        if use_diff == self._diffusion_decoder and self.vae_decoder is (
            self._diffvae if use_diff else self._conv_vae_decoder
        ):
            return
        outgoing = self.vae_decoder
        if outgoing is not None and outgoing.is_loaded():
            outgoing.deallocate_weights()
        self._diffusion_decoder = use_diff
        self.vae_decoder = self._diffvae if use_diff else self._conv_vae_decoder
        self._register_coresident_exclusions()
        logger.info(
            f"LTX-2.5: decoding {width}x{height}x{num_frames} with the {'DiffVAE' if use_diff else 'conv'} decoder"
        )

    def _ensure_shape(self, num_frames: int, height: int, width: int) -> None:
        """Serve a canvas/length other than the create-time one.

        The latent upsampler and the conv decoder pin their GroupNorm3D and conv shapes at construction.
        Each shape keeps its own pair: the outgoing pair is evicted (its weights stay in host RAM under
        TT_DIT_HOST_OFFLOAD, or in the disk cache) and stashed, and a returning shape gets its pair back.
        The DiffVAE is shape-agnostic and is never stashed.
        """
        key = (num_frames, height, width)
        cur = (self._init_num_frames, self._init_height, self._init_width)
        if key == cur:
            return
        bank = self.__dict__.setdefault("_shape_bank", collections.OrderedDict())
        outgoing = (self.upsampler, self._conv_vae_decoder)
        for module in outgoing:
            if module is not None and module.is_loaded():
                module.deallocate_weights()
        incoming = bank.pop(key, None)
        bank[cur] = (self.upsampler, self._upsampler_nf, self._conv_vae_decoder, self._vae_decoder_nf)
        # Each stashed pair keeps its host copy under TT_DIT_HOST_OFFLOAD (~11 GB per 1536x1024 shape): keep the
        # pinned (boot-warmed) shapes plus the LTX_SHAPE_BANK_MAX most recent others; older ones are rebuilt from
        # the checkpoint when they return.
        keep = max(0, int(os.environ.get("LTX_SHAPE_BANK_MAX", "2")))
        pinned = self.__dict__.get("pinned_shapes", set())
        others = [k for k in bank if k not in pinned]
        for old_key in others[: max(0, len(others) - keep)]:
            del bank[old_key]
            logger.info(f"LTX-2.5: dropped stashed shape {old_key} (LTX_SHAPE_BANK_MAX={keep})")
        self._init_num_frames, self._init_height, self._init_width = key
        if incoming is not None:
            self.upsampler, self._upsampler_nf, self._conv_vae_decoder, self._vae_decoder_nf = incoming
        else:
            self.upsampler = self._new_upsampler(num_frames)
            self._upsampler_nf = num_frames
            diffusion, self._diffusion_decoder = self._diffusion_decoder, False
            self.vae_decoder, self._vae_decoder_nf = self._conv_vae_decoder, None  # forces the rebuild here
            LTXDistilledPipeline._ensure_vae_decoder_frames(self, num_frames)
            self._conv_vae_decoder = self.vae_decoder
            self._diffusion_decoder = diffusion
        self.vae_decoder = self._diffvae if self._diffusion_decoder else self._conv_vae_decoder
        self._register_coresident_exclusions()
        self._release_shape_buffers()
        logger.info(f"LTX-2.5: serving shape {key} (was {cur}); {len(bank)} other shape(s) stashed")
        if os.environ.get("LTX_DEBUG_SHAPE_REFS") == "1":
            self._log_live_shape_modules()

    def _log_live_shape_modules(self) -> None:
        """Debug (LTX_DEBUG_SHAPE_REFS=1): count live upsampler / conv-decoder instances against the ones the
        pipeline still holds, and name what keeps an orphan alive."""
        import gc

        from ...models.upsampler.latent_upsampler_ltx import LTXLatentUpsampler
        from ...models.vae.vae_ltx import LTXVideoDecoder

        gc.collect()
        held = {id(self.upsampler), id(self._conv_vae_decoder)}
        for ups, _unf, dec, _dnf in self.__dict__.get("_shape_bank", {}).values():
            held |= {id(ups), id(dec)}
        live = [o for o in gc.get_objects() if isinstance(o, (LTXLatentUpsampler, LTXVideoDecoder))]
        orphans = [o for o in live if id(o) not in held]
        logger.info(
            f"LTX-2.5 refs: {len(live)} live upsampler/decoder objects, {len(held)} held, {len(orphans)} orphaned"
        )
        for o in orphans[:2]:
            refs = [r for r in gc.get_referrers(o) if r is not orphans and r is not live]
            desc = []
            for r in refs[:6]:
                owners = [type(x).__name__ for x in gc.get_referrers(r)[:3] if x is not refs]
                desc.append(f"{type(r).__name__}{'<-' + ','.join(owners) if owners else ''}")
            logger.info(f"LTX-2.5 refs: orphan {type(o).__name__} held by {desc}")

    def _register_coresident_exclusions(self) -> None:
        """Exclusion sets only grow (``register_coresident_exclusions`` adds), so every rebuilt or stashed
        upsampler / video decoder would stay referenced -- with its TT_DIT_HOST_OFFLOAD host copies -- for the
        server's life. Drop the ones that are no longer current before re-registering the current ones."""
        from ...layers.module import Module
        from ...models.upsampler.latent_upsampler_ltx import LTXLatentUpsampler
        from ...models.vae.vae_ltx import LTXVideoDecoder

        current = {id(m) for m in (self.upsampler, self.vae_decoder, getattr(self, "_conv_vae_decoder", None))}
        current.add(id(getattr(self, "_diffvae", None)))

        def stale(x) -> bool:
            return isinstance(x, (LTXLatentUpsampler, LTXVideoDecoder, DiffVAEDecoder)) and id(x) not in current

        live = [m for m in vars(self).values() if isinstance(m, Module)]
        live += [s.model for s in getattr(self, "transformer_states", [])]
        pair = getattr(self, "gemma_encoder_pair", None)
        if pair is not None:  # wired once, at its first build, against the boot-time decoder
            live += [m for m in vars(pair).values() if isinstance(m, Module)]
        for m in live:
            if m.coresident_exclusions:
                m.coresident_exclusions = {x for x in m.coresident_exclusions if not stale(x)}
            peers = getattr(m, "_coresident_peers", None)
            if peers:
                m._coresident_peers = [x for x in peers if not stale(x)]
        super()._register_coresident_exclusions()

    def decode_latents(self, *args, **kwargs):
        out = super().decode_latents(*args, **kwargs)
        if self._diffusion_decoder and self.dynamic_load:
            # The DiffVAE keeps its neighborhood-attention plans on device; next to a reloaded bf16 DiT they leave
            # the stage-2 activations short of DRAM, so they go after every decode and are rebuilt by the next.
            from ...layers import neighborhood_attention_plan as na_plan

            na_plan._GATHER_DEVICE_PLAN_CACHE.clear()
            na_plan._BRICKED_PLAN_CACHE.clear()
            # Its halo-exchange ping-pong buffers (GBs at 720p) would also stay cached until a shape change.
            self.vae_ccl_manager.release_ping_pong_buffers()
            import gc

            gc.collect()
        return out

    def _drop_shape_keyed_device_caches(self) -> None:
        """Device tensors memoized per shape outside the CCL managers: the DiffVAE's neighborhood-attention plans
        and RoPE tables (instance caches -- clearing only the module-level plan caches left these holding the
        plans), the key-phase gather indices, and the audio / mask helpers' zero and triangle tables. Each new
        canvas added a set that nothing freed, so the heap the DiT reloads into shrank with every shape until a
        stage 2 no longer found a contiguous block. Dropped on shape change only: rebuilding the DiffVAE's
        plans costs ~11 s at 720p, which a repeat of the same canvas should not pay."""
        from ...layers import audio_ops
        from ...layers import neighborhood_attention as na
        from ...layers.module import Module
        from ...utils import tensor as tt_tensor

        for cache in (na._GATHER_INDEX_CACHE, audio_ops._ZEROS_CACHE, tt_tensor._tril_cache, tt_tensor._triu_cache):
            cache.clear()
        stack = [self._diffvae] if getattr(self, "_diffvae", None) is not None else []
        while stack:
            module = stack.pop()
            for name in ("_plan_cache", "_rope_cache", "_fused_rope_cache"):
                cache = getattr(module, name, None)
                if isinstance(cache, dict):
                    cache.clear()
            if isinstance(module, Module):
                stack.extend(child for _, child in module.named_children())

    def release_device_memory(self) -> None:
        """Recover from a device out-of-memory under dynamic load: page every module off the chips and drop
        the per-shape device caches and the program cache. Everything reloads on demand (host copies under
        TT_DIT_HOST_OFFLOAD), so the next generate starts from an empty, unfragmented DRAM."""
        import gc

        from ...layers.module import Module

        modules = [m for m in vars(self).values() if isinstance(m, Module)]
        modules += [s.model for s in self.transformer_states]
        for m in modules:
            if m.is_loaded():
                m.deallocate_weights()
        pair = getattr(self, "gemma_encoder_pair", None)
        if pair is not None:
            for m in vars(pair).values():
                if isinstance(m, Module) and m.is_loaded():
                    m.deallocate_weights()
        self._release_shape_buffers()
        self.mesh_device.clear_program_cache()
        gc.collect()

    def residency_report(self) -> str:
        """Which modules hold device weights now, and how many shapes are stashed (server memory log)."""
        from ...layers.module import Module

        loaded = sorted({name for name, m in vars(self).items() if isinstance(m, Module) and m.is_loaded()})
        for i, state in enumerate(self.transformer_states):
            if state.model.is_loaded():
                loaded.append(f"dit[{i}]")
        bank = self.__dict__.get("_shape_bank", {})
        return f"resident [{', '.join(loaded)}]; {len(bank)} stashed shape(s) {sorted(bank)}"

    def _release_shape_buffers(self) -> None:
        """Free the device buffers that are cached per shape and would otherwise pile up as the served
        shape changes: CCL ping-pong buffers and the DiffVAE's neighborhood-attention plans. Captured
        traces point at the former, so this is paired with the server's re-capture after an eager gen."""
        import gc

        from ...layers import neighborhood_attention_plan as na_plan

        freed = sum(
            m.release_ping_pong_buffers() for m in {id(m): m for m in (self.ccl_manager, self.vae_ccl_manager)}.values()
        )
        # The stage transition's persistent inputs are sized for one shape; the next transition reallocates.
        self._t12_io = None
        na_plan._GATHER_DEVICE_PLAN_CACHE.clear()
        na_plan._BRICKED_PLAN_CACHE.clear()
        if self.dynamic_load:
            # Not under static loading: its captured traces (the audio decode's at least) hold some of these
            # tensors, and freeing them let the next eager gen's allocations land where a replay writes --
            # an I2V after a canvas round trip decoded to noise. The static profile serves two canvases, so
            # its caches stay bounded anyway.
            self._drop_shape_keyed_device_caches()
        gc.collect()
        # Conv ops keep their halo/sliding-window config tensors in L1_SMALL for as long as their program is
        # cached, one set per shape; past half the pool, drop the program cache (binaries stay in the JIT cache).
        view = ttnn.get_memory_view(self.mesh_device, ttnn.BufferType.L1_SMALL)
        used, total = view.total_bytes_allocated_per_bank, view.total_bytes_per_bank
        if total and used > total // 2:
            self.mesh_device.clear_program_cache()
            logger.info(f"LTX-2.5: L1_SMALL {used}/{total} B per bank in use; cleared the program cache")
        logger.info(f"LTX-2.5: released {freed} cached CCL buffers and the DiffVAE plan caches")

    def encode_prompts(self, prompts, *, use_cache: bool = True):
        """Memoize the last few single-prompt encodes in RAM, so ``predict_num_frames`` followed by
        ``generate`` encodes once (the Gemma-4 pair has no disk-cache identity)."""
        if len(prompts) != 1:
            return super().encode_prompts(prompts, use_cache=use_cache)
        memo = self.__dict__.setdefault("_prompt_memo", collections.OrderedDict())
        key = prompts[0]
        if key in memo:
            memo.move_to_end(key)
            return memo[key]
        result = super().encode_prompts(prompts, use_cache=use_cache)
        memo[key] = result
        while len(memo) > 16:
            memo.popitem(last=False)
        return result

    def predict_num_frames(self, prompt: str, *, min_seconds: float = 1.0, max_seconds: float = 20.0) -> int:
        """Upstream auto-duration: the LTX-2.5 duration head reads the prompt's connector outputs and
        predicts the shot length, clamped to [min_seconds, max_seconds] and snapped to 8k+1 frames."""
        from ...models.duration_head_ltx import DurationHead, seconds_to_num_frames

        head = self.__dict__.get("_duration_head")
        if head is None:
            path = default_ltx25_path(LTX25_DURATION_HEAD)
            if path is None:
                raise FileNotFoundError(f"LTX-2.5 duration head not found ({LTX25_DURATION_HEAD})")
            head = self._duration_head = DurationHead.from_checkpoint(path)
        if prompt not in self.__dict__.get("_prompt_memo", {}):
            self.gemma_encoder_pair.ensure_loaded()  # dynamic_load pages the encoder out between gens
        ((v_embeds, a_embeds),) = self.encode_prompts([prompt], use_cache=self.dynamic_load)
        v = v_embeds if v_embeds.dim() == 3 else v_embeds.unsqueeze(0)
        a = None if a_embeds is None else (a_embeds if a_embeds.dim() == 3 else a_embeds.unsqueeze(0))
        seconds = float(head(v, a).item())
        frames = seconds_to_num_frames(
            seconds, fps=self.fps, min_frames=round(min_seconds * self.fps), max_frames=round(max_seconds * self.fps)
        )
        logger.info(f"duration head: {seconds:.2f} s -> {frames} frames @ {self.fps:g} fps")
        return frames

    def reset_traces(self) -> None:
        """Release every captured trace, the stage transition's included, so the next traced gen captures
        afresh. A trace bakes buffer addresses; once an eager gen of another shape has allocated (and the
        dynamic-load reloads have re-placed weights around it), replaying the old captures reads garbage."""
        self.release_traces()
        for tracer in type(self)._stage_transition._tracers_keyed.get(self, {}).values():
            tracer.release_trace()
        self._t12_io = None
        # The Gemma encode trace too: it is replayed for every new prompt, and its activations were laid out
        # around the boot-time placement. After a shape swap reloads the home upsampler/decoder elsewhere, an
        # old capture's replay overwrote the decoder weights (every later clip decoded to noise).
        # warmup_buffers re-captures it last, above everything resident.
        pair = getattr(self, "gemma_encoder_pair", None)
        if pair is not None and hasattr(pair, "release_trace"):
            pair.release_trace()

    def rewarm(self) -> None:
        """Return to the traced (create-time) shape and capture its traces afresh, the way construction
        does: warmup_buffers preallocates every held trace input before any capture, so the captures
        write nothing. A lazy capture at gen time would upload inside the capture and be refused."""
        nf, h, w = self.__dict__.setdefault("_home_shape", (self._init_num_frames, self._init_height, self._init_width))
        self._ensure_shape(nf, h, w)
        self._select_decoder(nf, h, w)
        self.reset_traces()
        self.warmup_buffers(num_frames=nf, height=h, width=w)

    def generate(self, prompt: str, *, num_frames: int = 121, height: int = 512, width: int = 768, **kwargs):
        # The create-time shape is the traced one; the audio decoders' traces bake its clip length, and
        # their tracers do not self-warm before a capture, so any other length decodes audio eager.
        home = self.__dict__.setdefault("_home_shape", (self._init_num_frames, self._init_height, self._init_width))
        self._ensure_shape(num_frames, height, width)
        self._select_decoder(num_frames, height, width)
        mel_d, voc = self.tt_mel_decoder, self.tt_vocoder_with_bwe
        away = (num_frames, height, width) != home and mel_d is not None and voc is not None
        saved = (mel_d.use_trace, voc.use_trace, voc.use_trace_bwe) if away else None
        if away:
            mel_d.use_trace = voc.use_trace = voc.use_trace_bwe = False
        try:
            return super().generate(prompt, num_frames=num_frames, height=height, width=width, **kwargs)
        finally:
            if away:
                mel_d.use_trace, voc.use_trace, voc.use_trace_bwe = saved

    def _prepare_vae(self) -> None:
        if not self._diffusion_decoder:
            super()._prepare_vae()
            return
        decoder = self.vae_decoder
        if decoder.requires_exclusive_residency:
            for module in self._video_decode_evictable():
                module.deallocate_weights()
        elif self.dynamic_load:
            # A sharded stage 5 can sit beside the DiT at 720p but not at 1536x1024 and up. Under dynamic
            # load the DiT is paged out before the next gen anyway, so dropping it here costs nothing.
            for state in self.transformer_states:
                state.model.deallocate_weights()
        if decoder.is_loaded():
            return
        path = self._ltx25_diffvae_path
        # No conv3d blocking to key on; the parameter layout is keyed because the deterministic
        # block options change which parameters exist.
        cache_module.load_model(
            decoder,
            model_name=os.path.basename(path).removesuffix(".safetensors"),
            subfolder=f"diffvae/{decoder.parameter_layout()}",
            parallel_config=self.parallel_config,
            mesh_shape=tuple(self.mesh_device.shape),
            mesh_device=self.mesh_device,
            get_torch_state_dict=lambda: decoder.torch_state_from_checkpoint(path),
        )
        logger.info("Loaded TTNN DiffVAE decoder")
        from ...utils.memory_log import log_dram

        log_dram(self.mesh_device, "after DiffVAE prepare")

    @classmethod
    def create_pipeline(
        cls,
        mesh_device: ttnn.MeshDevice,
        *,
        checkpoint_name: str | None = None,
        gemma_path: str | None = None,
        text_encoder: str | None = None,
        transformer: str | None = None,
        video_vae: str | None = None,
        audio_vae: str | None = None,
        upsampler: str | None = None,
        diffusion_decoder: bool = False,
        **kwargs,
    ) -> "LTX25DistilledPipeline":
        """Resolve the LTX-2.5 split paths, then build via the shared mesh defaults.

        ``diffusion_decoder`` selects the DiffVAE over the conv decoder; ``diffvae_options`` (a
        :class:`DiffVAEOptions`, through ``kwargs``) says how it runs.
        """
        text_encoder = (
            text_encoder
            or gemma_path
            or os.environ.get("LTX25_TEXT_ENCODER_PATH")
            or default_ltx25_path(LTX25_TEXT_ENCODER)
        )
        transformer = transformer or checkpoint_name or default_ltx25_path(LTX25_DISTILLED_TRANSFORMER)
        video_vae = video_vae or default_ltx25_video_vae(diffusion=False)
        diffvae = default_ltx25_video_vae(diffusion=True) if diffusion_decoder else None
        audio_vae = audio_vae or default_ltx25_path(LTX25_AUDIO_VAE)
        upsampler = upsampler or default_ltx25_path(LTX25_SPATIAL_UPSAMPLER)
        paths = {
            "text_encoder": text_encoder,
            "transformer": transformer,
            "video_vae": video_vae,
            "audio_vae": audio_vae,
            "upsampler": upsampler,
        }
        if diffusion_decoder:
            paths["diffvae"] = diffvae
        absent = [name for name, path in paths.items() if not path]
        if absent:
            raise FileNotFoundError(
                "LTX-2.5 split checkpoints missing: "
                + ", ".join(absent)
                + " (set LTX25_ROOT or populate ~/.cache/ltx-checkpoints/ltx-2.5; the conv video VAE "
                f"also resolves from LTX25_VIDEO_VAE or {LTX25_VIDEO_VAE_CONV_DEFAULT}, and "
                "LTX25_VAE_FALLBACK_23=1 opts into a local 2.3 monolith)"
            )
        if not os.path.isfile(video_vae):
            raise FileNotFoundError(f"LTX-2.5 video VAE {video_vae} does not exist")
        if "ltx-2.3" in os.path.basename(video_vae) or "LTX-2.3" in video_vae:
            logger.warning(f"LTX-2.5 conv video VAE falling back to 2.3 monolith {video_vae}")
        if ltx25_text_encoder_is_stale(text_encoder):
            logger.warning(
                f"STALE LTX-2.5 TEXT ENCODER: {text_encoder} is the pre-2026-08-17 Gemma-4 file that "
                "Lightricks replaced (HF commit 1b92891ced) to match the 2.5 DiT. Point "
                "LTX25_TEXT_ENCODER_PATH at text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors "
                "from revision 49b093a39c or later."
            )
        with safe_open(transformer, framework="pt") as f:
            version = (f.metadata() or {}).get("model_version", "?")
        logger.info(
            f"LTX-2.5 distilled paths (model_version={version}): text={text_encoder}, dit={transformer}, "
            f"video_vae={video_vae}, diffvae={diffvae}, audio_vae={audio_vae}, upsampler={upsampler}"
        )
        return super().create_pipeline(
            mesh_device,
            checkpoint_name=transformer,
            gemma_path=text_encoder,
            video_vae_path=video_vae,
            audio_vae_path=audio_vae,
            upsampler_path=upsampler,
            diffvae_path=diffvae,
            diffusion_decoder=diffusion_decoder,
            **kwargs,
        )
