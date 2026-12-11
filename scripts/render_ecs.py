from __future__ import annotations

import argparse
import os
from pathlib import Path
from string import Template


def render(template_path: Path, output_path: Path) -> None:
    template = Template(template_path.read_text(encoding="utf-8"))
    missing = sorted(name for name in template.get_identifiers() if not os.getenv(name))
    if missing:
        raise ValueError(f"Variables requises absentes: {', '.join(missing)}")
    output_path.write_text(template.substitute(os.environ), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rend un gabarit ECS avec les variables d'environnement.")
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.template, args.output)


if __name__ == "__main__":
    main()
