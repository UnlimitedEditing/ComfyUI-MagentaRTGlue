# ComfyUI-MagentaRTGlue

ComfyUI node for Google's Magenta RealTime 2 (MRT2): text to music through the JAX backend on an NVIDIA GPU.
Probe for Graydient. Code Apache-2.0; MRT2 weights CC-BY-4.0 (Google DeepMind), see the model card for usage terms.

Needs Python >= 3.12, `magenta-rt==3.0.0`, `jax`/`jaxlib` 0.12.x with the CUDA 13 plugin. Weights live under
`<ComfyUI>/models/magenta/magenta-rt-v3/` (checkpoints/ and resources/ from `google/magenta-realtime-2`).
