"""ComfyUI node for Google Magenta RealTime 2 (MRT2): text -> music through the JAX backend on an NVIDIA GPU.

PROBE (2026-12-09). No ComfyUI node pack for Magenta RealTime 3 existed on release day; MRT3 (audio-to-audio
accompaniment) has no JAX audio-input path in magenta-rt 3.0.0 (only the Apple MLX `.mlxfn` path takes input audio),
so this wraps MRT2 (text-steered), which the JAX backend supports. Install:

    pip install magenta-rt "jax[cuda13]"   (Graydient: bare pins, extras may be dropped; needs Python >= 3.12; sequence-layers needs jax >= 0.12)

Weights (staged by the workflow's concept_mapping, ~11 GB) go under <models>/magenta/magenta-rt-v3/ :
    checkpoints/mrt2_base.safetensors  (and mrt2_small.safetensors)
    resources/musiccoca/*.tflite, spm.model          (style model, runs on CPU via ai-edge-litert)
    resources/spectrostream/{decoder,encoder,quantizer}.safetensors
from google/magenta-realtime-2 (code Apache-2.0, weights CC-BY-4.0: credit "Magenta RealTime 2, Google DeepMind").
"""
import os
import time

import numpy as np

import folder_paths

MAGENTA_ROOT = os.path.join(folder_paths.models_dir, "magenta")
os.environ.setdefault("MAGENTA_HOME", MAGENTA_ROOT)  # magenta_rt appends /magenta-rt-v3
# v1 run: XLA "Failed to get configs ... No candidates could be compiled" on an RTX 5090 (sm_120) with the bare JAX
# CUDA13 plugin. Skip Triton GEMM fusion (needs ptxas) and let cuBLAS do the matmuls; harmless where Triton works.
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_triton_gemm=false").strip()

_CACHE = {}


class MagentaRT2TextToMusic:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": "disco funk"}),
                "seconds": ("FLOAT", {"default": 20.0, "min": 2.0, "max": 120.0, "step": 0.5}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1}),
                "model": (["mrt2_base", "mrt2_small"], {"default": "mrt2_base"}),
                "temperature": ("FLOAT", {"default": 1.3, "min": 0.1, "max": 2.0, "step": 0.05}),
                "top_k": ("INT", {"default": 40, "min": 1, "max": 250}),
                "cfg_style": ("FLOAT", {"default": 3.0, "min": -1.0, "max": 8.0, "step": 0.1}),
            }
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "MagentaRT"

    def generate(self, prompt, seconds, seed, model, temperature, top_k, cfg_style):
        import torch
        try:
            import jax
            from magenta_rt import MagentaRTJax
        except ImportError as e:
            raise RuntimeError("magenta-rt[jax] is not installed (pip install magenta-rt 'jax[cuda13]'): %s" % e)
        print("MagentaRT2: jax devices:", jax.devices(), flush=True)
        if not any(d.platform in ("gpu", "cuda") for d in jax.devices()):
            raise RuntimeError("JAX sees no GPU (devices=%s): a CPU run would blow the time budget" % jax.devices())

        root = os.path.join(MAGENTA_ROOT, "magenta-rt-v3")
        ckpt = os.path.join(root, "checkpoints", model + ".safetensors")
        if not os.path.isfile(ckpt):
            raise RuntimeError("Magenta weights missing: %s (concept_mapping did not stage them)" % ckpt)

        t0 = time.time()
        mrt = _CACHE.get(model)
        if mrt is None:
            mrt = MagentaRTJax(size=model, temperature=temperature, top_k=top_k,
                               cfg_scales={"musiccoca": cfg_style, "notes": 1.0, "drums": 1.0})
            _CACHE[model] = mrt
        print("MagentaRT2: model ready in %.1fs" % (time.time() - t0), flush=True)

        # one MusicCoCa style embedding from the prompt (use_mapper as in the repo's CLI)
        emb = mrt.embed_style(prompt or "disco funk", use_mapper=True, seed=int(seed))
        frames = int(round(seconds * 25))
        from magenta_rt.jax.model import MUSICCOCA
        t1 = time.time()
        wav, _ = mrt.generate(conditioning={MUSICCOCA.key: emb}, frames=frames,
                              cfg_scales={"musiccoca": cfg_style}, temperature=temperature, top_k=int(top_k))
        el = time.time() - t1
        print("MagentaRT2: %d frames in %.1fs (%.1f steps/s, 25 = real time)" % (frames, el, frames / el), flush=True)

        s = np.asarray(wav.samples if hasattr(wav, "samples") else wav, dtype=np.float32)  # [T, 2]
        if s.ndim == 1:
            s = np.stack([s, s], axis=1)
        w = torch.from_numpy(np.ascontiguousarray(s.T)).unsqueeze(0).float()  # [1, 2, T]
        return ({"waveform": w, "sample_rate": int(getattr(wav, "sample_rate", 48000))},)


NODE_CLASS_MAPPINGS = {"MagentaRT2TextToMusic": MagentaRT2TextToMusic}
NODE_DISPLAY_NAME_MAPPINGS = {"MagentaRT2TextToMusic": "Magenta RealTime 2 Text to Music"}
