"""Run the frozen two-rate balanced-loss procedure with a wider model constructor."""

import json
import sys
from pathlib import Path
import train_balanced_occupancy as procedure
from wide_occupancy_model import ARCHITECTURE, make_model


def main():
    # This isolated CLI reuses the unchanged optimizer, sampling and selection code.
    procedure.make_model = make_model
    procedure.ARCHITECTURE = ARCHITECTURE
    procedure.main()
    output = Path(sys.argv[1]) / 'results.json'
    result = json.loads(output.read_text())
    result['hypothesis'] = 'Separate feature-map resolution from total parameter count'
    result['comparison'] = 'stride8 width256 versus stride4 width64; near-matched parameters, same data/loss/rates/steps/batch32'
    output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
