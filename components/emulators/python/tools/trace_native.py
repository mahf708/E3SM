"""Run fme's own coupled evaluator with every network step recorded (see ``e3sm_fme/trace.py``).

Usage: E3SM_FME_TRACE_DIR=DIR python trace_native.py CONFIG.yaml
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e3sm_fme import trace  # noqa: E402

trace.install_from_environment()
from fme.core.distributed.distributed import Distributed  # noqa: E402
from fme.coupled.inference.evaluator import main  # noqa: E402

if __name__ == "__main__":
    with Distributed.context():
        main(yaml_config=sys.argv[1])
