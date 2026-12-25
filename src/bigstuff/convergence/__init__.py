"""The convergence protocol: blind round 1, deterministic matching, tiers by model family.

Bigstuff's only protocol, run by `bigstuff review`. The pure functions (families, anchors,
matching, tiers) are separate from the engine that calls the reviewer CLIs, so every rule
table has a table-driven test.
"""
