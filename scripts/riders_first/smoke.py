"""The smoke of the bags for what a film's run was given. python smoke.py GIVEN OUT"""

import json
import sys
from pathlib import Path

from real2sim.contract import Course, call
from real2sim.debris.modules import smoke

LEFT_OUT = ["doorfrontwindow", "doorwindowfrontleft"]


def main() -> None:
    given, out = Path(sys.argv[1]), Path(sys.argv[2])
    ride = Course.load(given / "ride")
    if not (ride.settings.get("vents") or {}).get("driver", {}).get("gas_kg"):  # one of before the runs said so
        ride.settings["vents"] = json.loads((Path(__file__).parent / "vents.json").read_text())
        ride.save(given / "said")
    inputs = {name: given / name for name in ("structure", "course", "skin", "riders", "ride", "impact")}
    inputs |= {"camera": given / "right", "appearance": given / "look-right"}
    inputs |= {"ride": given / "said"} if (given / "said").exists() else {}
    inputs |= {"loose": given / "loose"} if (given / "loose").exists() else {}
    made = call(smoke, inputs, out, {"left_out": LEFT_OUT})
    print(sorted(inputs), json.dumps(made.notes), flush=True)


if __name__ == "__main__":
    main()
