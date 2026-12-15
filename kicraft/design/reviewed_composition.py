"""Typed proposals and cross-sheet connectivity for reviewed electrical blocks."""

from dataclasses import dataclass
from collections import defaultdict

from .architecture_intent import ArchitectureIntent
from .models import Architecture, BOM, FunctionalSpec


@dataclass(frozen=True)
class ReviewedDraft:
    spec: FunctionalSpec
    architecture: ArchitectureIntent


def verify_crossings(architecture: Architecture, bom: BOM) -> None:
    """A repeated local label is not a connection between two sheets."""
    declared = {n.name: {p.sheet for p in n.endpoints} for n in architecture.inter_sheet_nets}
    actual = defaultdict(set)
    for net in bom.connections:
        actual[net.net_name].add(net.sheet)
    for net, sheets in actual.items():
        if len(sheets) > 1 and net != "GND" and not sheets <= declared.get(net, set()):
            raise ValueError(f"{net}: unproven inter-sheet connection")
