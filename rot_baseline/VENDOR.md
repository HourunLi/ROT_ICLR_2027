# Vendored Render-of-Thought Baseline

This directory is a vendored (copied, not git-subtree'd) snapshot of the
official Render-of-Thought training code, used as the concrete integration
target for `rot_extensions/` from the parent repository.

- Source: https://github.com/TencentBAC/RoT
- Vendored commit: `68fa3d15a7470e78ec08cdc835dcadcf1530ae94`
- Vendored on: 2026-08-14
- Dropped from the upstream tree: `docs/` (project-page assets, unrelated to
  training).

## What changed from upstream

This is a snapshot, not a live fork -- upstream changes are not
automatically pulled in. Local modifications on top of the vendored
snapshot are tracked in `docs/CHANGES_FROM_UPSTREAM.md` (added alongside the
first patch on top of this vendor). To refresh to a newer upstream commit,
re-vendor a fresh copy and manually reapply (or rebase) the changes listed
there -- do not attempt an automatic merge against this directory's history,
since it has none.

## Why vendor at all

`rot_extensions/` is designed to be model/trainer-agnostic (see the parent
repository's README), but "attach a trainer adapter to the official
`scripts/train.py`" only means something concrete against real code. Vendoring
gives this repository something to actually modify, test import-ability of,
and diff against, rather than a set of instructions referring to a script
nobody here can see.
