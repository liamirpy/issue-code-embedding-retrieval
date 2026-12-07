"""Generate one explicitly hypothetical, source-grounded investigation query."""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from synthetic_retrieval_v1.generation.generate_functional import grounded_pipeline, main


def troubleshooting_pipeline(packet, ask, state=None):
    return grounded_pipeline(packet, ask, state, query_type="hypothetical_troubleshooting")


if __name__ == "__main__":
    raise SystemExit(main(
        default_config=Path(__file__).resolve().parents[1] / "configs/troubleshooting.yaml",
        query_type="hypothetical_troubleshooting",
    ))
