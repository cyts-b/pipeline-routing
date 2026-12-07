"""User-defined edge cost model of the example in docs/cost_models.md."""


def terrain_power_law(flow, length, terrain, fixed, coefficient, exponent):
    """Cost of one edge: length x terrain x (fixed + coefficient x flow**exponent)."""
    return length * terrain * (fixed + coefficient * flow**exponent)


def power_law(flow, length, k, exponent):
    """Cost of one edge: k x length x flow**exponent (concave for exponent < 1)."""
    return k * length * flow**exponent
