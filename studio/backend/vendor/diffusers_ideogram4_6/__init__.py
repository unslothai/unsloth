# Unsloth guard, not upstream source. The vendor directory is appended to sys.path for truststore, which would make
# this directory importable as `diffusers_ideogram4_6`. Its modules must only be loaded by file path through
# core.inference.diffusion_ideogram4_6._load_vendored(), so a package import fails loudly instead.
raise ImportError(
    "diffusers_ideogram4_6 is vendored source loaded by "
    "core.inference.diffusion_ideogram4_6._load_vendored(), not an importable package"
)
