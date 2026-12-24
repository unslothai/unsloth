# Runs in the pytest process and in every spawned rank that unpickles a function of a tests module.
from ._shared.mkl_first_call import install as _install

_install()
del _install
