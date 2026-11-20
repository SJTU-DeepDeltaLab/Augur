"""Augur: a frozen video DiT run as a physicist pass (object-level motion plan) and a painter pass
(video rendered from appearance-transport maps of that plan), with two private LoRA adapters.

Sub-packages: ``geometry`` (cells, scene ray casting, transport maps), ``model`` (two-role
wrappers, heads, consensus, plan), ``data`` (cache readers, prompts, video I/O), ``cache``
(cache builders), ``utils``; entry points ``augur.train``, ``augur.sample``,
``augur.export_weights``.
"""
__version__ = "1.0.0"
