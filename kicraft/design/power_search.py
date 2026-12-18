"""Enumerate simple DC conversion paths using registered circuit contracts.

Work backwards from a delivered load: the last converter's input demand is
what its predecessor must supply, not the current at the final voltage.
"""
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from math import fsum

from .power_envelope import assess, output_corners
from .recipes.models import RecipeDefinition
from .recipes.registry import registered_recipes
from .recipes.resolver import converter_electrical_candidates, converter_recipe_facts


@dataclass(frozen=True, slots=True)
class Stage:
    definition: RecipeDefinition
    output_v: float
    load_a: float
    input_a: float
    loss_w: float
    holds: tuple[str, ...]


def input_demand(definition: RecipeDefinition, estimate: float) -> float:
    reserve = definition.supply_current_reservations_a.get('input', 0.0)
    return max(reserve, estimate) if 'input' in definition.full_input_reservation_ports else reserve + estimate


def assess_path(input_v, stages, load_a):
    """Propagate source setpoint bounds forward and simultaneous demand backward."""
    result = []
    for index in reversed(range(len(stages))):
        definition, volts = stages[index]
        corners = output_corners(*stages[index - 1]) if index else input_v
        review = assess(definition, input_v=corners, output_v=volts, load_a=load_a)
        if not review.compatible:
            raise ValueError(f'{definition.recipe}: {review.holds[0]}')
        current = input_demand(definition, review.input_a)
        result.append(Stage(definition, volts, load_a, current, review.loss_w, review.holds))
        load_a = current
    return tuple(reversed(result))


def paths(input_v: tuple[float, float, float], target_v: float, demand_a: float,
          final_recipes: set[str]) -> Iterator[tuple[Stage, ...]]:
    """Shortest paths first. Never insert a step-up/down round trip or a repeated setpoint."""
    recipes = registered_recipes()
    low, _, high = input_v
    intermediates = sorted({v for row in recipes if row.selectable and row.definition.maturity == 'production'
                            if (facts := converter_recipe_facts(row.definition))
                            for v in facts['output_voltages_v']
                            if target_v < v < low or high < v < target_v})

    @cache
    def candidates(corners, volts):
        return converter_electrical_candidates(
            recipes, input_bounds_v=(corners[0], corners[-1]), output_v=volts,
            bound_ports={'input': 'power', 'output': 'power', 'gnd': 'power'},
        )

    def extend(volts, remaining, suffix):
        if remaining:
            sources = ((v, v, v) for v in intermediates if volts < v < low or high < v < volts)
        else:
            sources = (input_v,)
        for corners in sources:
            for definition in candidates(corners, volts):
                if not suffix and definition.recipe not in final_recipes:
                    continue
                if volts not in converter_recipe_facts(definition)['output_voltages_v']:
                    continue
                chain = ((definition, volts), *suffix)
                if remaining:
                    yield from extend(corners[1], remaining - 1, chain)
                else:
                    try:
                        yield assess_path(input_v, chain, demand_a)
                    except ValueError:
                        continue  # This exact chain fails its corner or current screen.

    for depth in range(len(intermediates) + 1):
        yield from extend(target_v, depth, ())


def allocations(domains, limit_a, *, budget=256):
    """Prune combinations whose cheapest remaining inputs cannot fit the inlet.

    A failed construction or unavailable order at the caller resumes the search.
    Keep branches separate even at equal voltage, and distinguish search exhaustion.
    """
    minima = [min(path[0].input_a for path in choices) for choices in domains]
    selected = []
    steps = 0

    def choose(index):
        nonlocal steps
        if index == len(domains):
            yield tuple(selected)
            return
        for path in domains[index]:
            steps += 1
            if steps > budget:
                raise ValueError(f'Power search inconclusive after {budget} branch choices.')
            if limit_a is not None and fsum([*(p[0].input_a for p in selected), path[0].input_a,
                                             *minima[index + 1:]]) > limit_a + 1e-9:
                continue
            selected.append(path)
            yield from choose(index + 1)
            selected.pop()

    yield from choose(0)
