"""Build the two required PDF deliverables."""

from __future__ import annotations

from .build_code_documentation import build as build_code_documentation
from .build_course_report import build as build_course_report


def main() -> None:
    build_course_report()
    build_code_documentation()


if __name__ == "__main__":
    main()
