"""Compare behavioural models on a service's labelled execution traces."""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.comparison.experiment import Experiment  # noqa: E402
from eval.comparison.retryservice.protocol import RetryServiceProtocol  # noqa: E402
from eval.comparison.rq.protocol import RQProtocol  # noqa: E402

PROTOCOLS = {"retryservice": RetryServiceProtocol, "rq": RQProtocol}


def parse_args(argv=None):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--service", choices=PROTOCOLS, default="retryservice")
    selected, _ = selector.parse_known_args(argv)
    protocol = PROTOCOLS[selected.service]()

    parser = argparse.ArgumentParser(description=__doc__, parents=[selector])
    parser.add_argument("--out", type=Path, help="Report directory")
    parser.add_argument("--retrain-prins", action="store_true", help="Ignore the cached PRINS model")
    parser.add_argument("--prins-k", type=int, default=2)
    parser.add_argument("--prins-u", type=int, default=1)
    parser.add_argument("--mint-timeout", type=int, default=300)
    protocol.configure_parser(parser)
    return protocol, parser.parse_args(argv)


def main(argv=None):
    protocol, args = parse_args(argv)
    return Experiment(protocol, args).run()


if __name__ == "__main__":
    sys.exit(main())
