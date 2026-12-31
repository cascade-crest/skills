# Cascade Crest skills

Each skill is one folder at the root with a `SKILL.md`. It must work when someone copies only that folder.

- Keep personal paths, machine names and secrets out. This repository is meant to become public.
- Before you write or review Python here, read `~/.pi/agent/coding-standards/python.md` and run its gate.
- Update the table in `README.md` when you add a skill.
- Commits reach `main` only through `land`, which runs the checks in `land.toml`. The mutation gate is `bash scripts/mutation-gate.sh` (about 3 minutes).
