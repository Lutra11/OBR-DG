import json

from obr_dg.config import parse_args
from obr_dg.engine.trainer import train_one


def main() -> None:
    cfg = parse_args()
    metrics = train_one(cfg)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
