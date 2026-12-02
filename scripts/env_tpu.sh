# Sourced by every run script: the process environment both frameworks share.
# torch_tpu 0.3.0 warns at import that glibc malloc can contend on the host and asks for tcmalloc
# to be preloaded (torch_tpu/_tcmalloc_check.py); every bench process, JAX included, runs with it.
# NO_TCMALLOC=1 skips it (the side run v5e-torchtpu030-ptmalloc-2026-12-02 had no preload).
TCMALLOC_LIB=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
if [ "${NO_TCMALLOC:-0}" != 1 ]; then
  if [ -f "$TCMALLOC_LIB" ]; then
    export LD_PRELOAD=$TCMALLOC_LIB
  else
    echo "warning: $TCMALLOC_LIB not found (apt install libtcmalloc-minimal4); running without it" >&2
  fi
fi
