"""Print PASS or FAIL for each part of a graph bundle."""
import json
import sys
import time
from pathlib import Path

from backend.services.graph_models import loader
from backend.services.graph_models.manifest import Manifest

directory = Path(sys.argv[1])
failed = False


def check(name, action):
    global failed
    try:
        result = action()
        print(f"PASS  {name}")
        return result
    except Exception as error:
        failed = True
        print(f"FAIL  {name}: {error}")


manifest = check("manifest", lambda: Manifest.model_validate_json((directory / "manifest.json").read_text("utf-8")))
if manifest:
    check("features", lambda: loader.load_static_table(manifest))
    model = check("weights", lambda: loader.build_model(manifest, directory / "weights.pt"))
    if model:
        fixture = json.loads((directory / "parity_fixture.json").read_text("utf-8"))

        def parity():
            started = time.perf_counter()
            difference = loader.check_parity(model, fixture)
            print(f"      difference {difference:.2e}, {(time.perf_counter() - started) * 1000:.1f} ms on CPU")
            assert difference <= loader.TOLERANCE, "outputs differ"

        check("parity fixture", parity)
sys.exit(1 if failed else 0)
