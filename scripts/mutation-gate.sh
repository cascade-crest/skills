set -eu
# mutmut keeps "survived" results when only tests change, so start clean.
if [ -d mutants ]; then rm -r -- mutants; fi
uv run mutmut run
uv run mutmut export-cicd-stats
uv run python - <<'PY'
import json
import sys
from pathlib import Path

from mutmut.stats import status_by_exit_code
from mutmut.utils.file_utils import walk_mutatable_files

total = 0
undetected = 0
for source in walk_mutatable_files():
    metadata = Path("mutants") / f"{source}.meta"
    if not metadata.is_file():
        sys.exit(f"mutation gate blocked: missing {metadata}")
    for name, code in json.loads(metadata.read_text())["exit_code_by_key"].items():
        total += 1
        status = status_by_exit_code[code]
        if code == 1 or status == "caught by type check":
            continue
        if status == "timeout" and code != 255:
            continue
        if status in {"survived", "no tests"}:
            undetected += 1
        else:
            sys.exit(f"mutation gate blocked: {name} returned {code!r}")
if total == 0:
    sys.exit("mutation gate blocked: no mutants")
stats = json.loads(Path("mutants/mutmut-cicd-stats.json").read_text())
if total != stats["total"]:
    sys.exit("mutation gate blocked: incomplete mutant results")
if undetected:
    sys.exit(
        f"mutation gate failed: {undetected} undetected; run `uv run mutmut results`"
    )
PY
