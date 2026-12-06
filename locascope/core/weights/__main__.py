"""`python -m locascope.core.weights where <name> [...]`: one path a name on stdout and nothing else (the shell scripts read it);
exit 1 with the message on stderr when any name has no file. Run it inside a job."""

import sys
from typing import Dict, List

from locascope.core.weights.Registry import AmbiguousWeights, MissingWeights, require


def main() -> int:
    args: List[str] = sys.argv[1:]
    if len(args) < 2 or args[0] != 'where':
        print('usage: python -m locascope.core.weights where <name> [...]', file=sys.stderr)
        return 2
    try:
        found: Dict[str, str] = require(args[1:])
    except (AmbiguousWeights, MissingWeights, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    for name in args[1:]:
        print(found[name])
    return 0


if __name__ == '__main__':
    sys.exit(main())
