"""Probe of the Kaggle TPU machine: packages, chips, speed of plain matrix work. No training, no data."""
import importlib, os, time, glob
for m in ("jax", "jaxlib", "torch", "torch_xla", "transformers", "tokenizers", "safetensors", "optax", "flax", "sklearn", "pandas", "scipy", "numpy"):
    try:
        print("PKG", m, getattr(importlib.import_module(m), "__version__", "?"), flush=True)
    except Exception as e:
        print("PKG", m, "MISSING", type(e).__name__, str(e)[:120], flush=True)
print("CPU", os.cpu_count(), "RAM GB", os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**30, "INPUT", glob.glob("/kaggle/input/*") + glob.glob("/kaggle/input/*/*"), flush=True)
import jax, jax.numpy as jnp
d = jax.devices(); print("DEVICES", len(d), d[0].device_kind, d[0].memory_stats(), flush=True)
f = jax.pmap(lambda x: jax.lax.fori_loop(0, 200, lambda i, y: (y @ x) * jnp.bfloat16(1e-3), x))
x = jnp.ones((len(d), 4096, 4096), jnp.bfloat16)
f(x).block_until_ready(); t = time.time(); f(x).block_until_ready(); t = time.time() - t
print(f"SPEED {200 * 2 * 4096**3 / t / 1e12:.0f} TFLOPS on every chip", flush=True)
