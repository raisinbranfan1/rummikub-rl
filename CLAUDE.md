# rummikub-rl

**Read `CONTINUITY.md` first** — it holds project state, goals, architecture
decisions, and gotchas. Keep it updated when milestones or decisions change.

Quick facts:
- `uv` project; run things with `uv run ...`; tests: `uv run pytest -q`
- Web UI: `uv run uvicorn rummikub.server:app --port 8765`
- Training artifacts in `runs/` (gitignored); resumes from
  `runs/checkpoints/latest.pt` automatically
- The RL action space is solver-enumerated candidates — never raw tile moves
