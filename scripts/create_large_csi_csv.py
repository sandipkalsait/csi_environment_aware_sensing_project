"""Create a large synthetic CSI CSV without holding it in memory."""

import argparse
from pathlib import Path


DEFAULT_TARGET_BYTES = 10_000_000_000
DEFAULT_SUBCARRIERS = 32
DEFAULT_CHUNK_ROWS = 10_000


def create_csi_csv(
    output_path: Path,
    target_bytes: int = DEFAULT_TARGET_BYTES,
    subcarriers: int = DEFAULT_SUBCARRIERS,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> None:
    if target_bytes <= 0 or subcarriers <= 0 or chunk_rows <= 0:
        raise ValueError("target_bytes, subcarriers, and chunk_rows must be positive.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = ",".join(
        ["timestamp", "packet_id", "rssi"]
        + [f"csi_{index}" for index in range(subcarriers)]
    )
    row = ",".join(["0.000", "0", "-45"] + ["0.000000"] * subcarriers)
    block = (row + "\n").encode("ascii") * chunk_rows

    with output_path.open("wb") as file:
        file.write((header + "\n").encode("ascii"))
        while file.tell() < target_bytes:
            file.write(block)

    print(f"Created {output_path} ({output_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/wifi-sensing/synthetic_10gb.csv"),
    )
    parser.add_argument("--target-bytes", type=int, default=DEFAULT_TARGET_BYTES)
    parser.add_argument("--subcarriers", type=int, default=DEFAULT_SUBCARRIERS)
    args = parser.parse_args()
    create_csi_csv(args.output, args.target_bytes, args.subcarriers)


if __name__ == "__main__":
    main()