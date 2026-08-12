"""Benchmark loaders and lazy factory used by the inference CLI."""

from __future__ import annotations

from typing import Any


def load_benchmark(benchmark_name: str) -> Any:
    if benchmark_name == "ExamGeo":
        from .examgeo import ExamGeo

        return ExamGeo()
    if benchmark_name == "GeoLaux_mini_en":
        from .geolaux import GeoLauxMiniEN

        return GeoLauxMiniEN()
    if benchmark_name == "GeoQA_en":
        from .geoqa import GeoQAEN

        return GeoQAEN()
    raise ValueError(f"Unsupported benchmark: {benchmark_name!r}.")
