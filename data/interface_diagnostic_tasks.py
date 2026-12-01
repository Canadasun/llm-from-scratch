"""Project-authored evaluation-only fixtures. Keep these families out of training."""

from data.format_probe_tasks import Probe, c

# Pair each reference with a plausible same-signature implementation that
# violates an edge case. The keys are distinct from the original raw probe.
TASKS = (
    (Probe("interface-hysteresis-transitions", "evaluation", "count_transitions", "values, low, high",
           "Start inactive. Activate at or above high. Deactivate at or below low. "
           "Count state changes. Assume low < high.",
           "    active = False\n    count = 0\n    for value in values:\n"
           "        next_active = value > low if active else value >= high\n"
           "        count += next_active != active\n        active = next_active\n    return count\n",
           [c([[], 2, 5], 0), c([[5, 4, 3, 2], 2, 5], 2),
            c([[2, 5, 5, 2, 5], 2, 5], 3), c([[3, 4, 3], 2, 5], 0)]),
     "    return sum(value >= high for value in values)\n"),
    (Probe("interface-wrapped-exclusive-width", "evaluation", "arc_width", "start, end, period",
           "Return the forward modular distance from start to end. Endpoints may be negative. "
           "If period is nonpositive, return zero.",
           "    return (end - start) % period if period > 0 else 0\n",
           [c([8, 2, 10], 4), c([-2, 11, 10], 3), c([4, 4, 10], 0), c([1, 2, 0], 0)]),
     "    return abs(end - start) % period if period > 0 else 0\n"),
    (Probe("interface-longest-anchored-word", "evaluation", "longest_anchor", "words, prefix",
           "Return the longest word that starts with prefix. Resolve equal lengths in input order. "
           "Return an empty string if none match.",
           "    best = ''\n    for word in words:\n"
           "        if word.startswith(prefix) and len(word) > len(best):\n"
           "            best = word\n    return best\n",
           [c([['ab', 'ac'], 'a'], 'ab'), c([['ba', 'aba', 'abba'], 'ab'], 'abba'),
            c([['ba'], 'ab'], ''), c([[], ''], '')]),
     "    return max((word for word in words if word.startswith(prefix)), "
     "key=lambda word: (len(word), word), default='')\n"),
    (Probe("interface-initial-plateau-width", "evaluation", "initial_plateau", "values",
           "Return the number of leading items equal to the first item. Return zero for an empty list.",
           "    if not values:\n        return 0\n    count = 0\n"
           "    for value in values:\n        if value != values[0]:\n            break\n"
           "        count += 1\n    return count\n",
           [c([[]], 0), c([[3, 3, 1, 3]], 2), c([[0]], 1), c([[-1, -1, -1]], 3)]),
     "    return values.count(values[0]) if values else 0\n"),
)
