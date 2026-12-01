"""Original Python training families for the curriculum breadth comparison."""

from data.verified_tasks import Task, case


def task(family, spec, source, cases, mutation):
    return Task(family, "train", spec, source, cases, mutation, source_file=__file__.split("/")[-1])


TASKS = (
    task("signed-base-digit-fold",
         "Convert a nonempty string of ASCII digits to an integer in the given base (2 through 10). "
         "Raise ValueError for an invalid base, empty string, or a digit outside the base.",
         'def fold_digits(text, base):\n    if not 2 <= base <= 10 or not text:\n'
         '        raise ValueError("base or digits")\n    total = 0\n    for char in text:\n'
         '        digit = ord(char) - ord("0")\n        if not 0 <= digit < base:\n'
         '            raise ValueError("digit")\n        total = total * base + digit\n    return total\n',
         [case(["101", 2], 5), case(["012", 3], 5), case(["2", 2], raises="ValueError"),
          case(["", 10], raises="ValueError"), case(["0", 1], raises="ValueError")],
         ("digit < base", "digit <= base")),
    task("first-fit-bucket-assignment",
         "Assign positive weights in input order to the first existing bucket whose remaining capacity fits. "
         "Open a new bucket otherwise. Return lists of weights in bucket order. Reject any weight above capacity.",
         'def first_fit(weights, capacity):\n    buckets = []\n    for weight in weights:\n'
         '        if weight > capacity:\n            raise ValueError("weight")\n'
         '        for bucket in buckets:\n            if sum(bucket) + weight <= capacity:\n'
         '                bucket.append(weight)\n                break\n        else:\n'
         '            buckets.append([weight])\n    return buckets\n',
         [case([[3, 3, 2, 2], 5], [[3, 2], [3, 2]]), case([[5, 1], 5], [[5], [1]]),
          case([[], 5], []), case([[6], 5], raises="ValueError")],
         ("+ weight <= capacity", "+ weight < capacity")),
    task("bounded-clock-overlap",
         "For two half-open intervals given by starts and ends, return their intersection length. "
         "Treat an interval with its end at or before its start as empty.",
         "def overlap_width(a_start, a_end, b_start, b_end):\n"
         "    return max(0, min(a_end, b_end) - max(a_start, b_start))\n",
         [case([1, 5, 3, 7], 2), case([1, 3, 3, 5], 0),
          case([-4, -2, -6, 0], 2), case([4, 2, -1, 6], 0)],
         ("min(a_end, b_end)", "max(a_end, b_end)")),
    task("stable-dictionary-inversion",
         "Invert a mapping of string keys to string values into a mapping from values to lists of keys. "
         "Preserve input order within each key list.",
         "def invert_groups(mapping):\n    result = {}\n"
         "    for key, value in mapping.items():\n        result.setdefault(value, []).append(key)\n    return result\n",
         [case([{}], {}), case([{"b": "x", "a": "x"}], {"x": ["b", "a"]}),
          case([{"a": "x", "b": "y"}], {"x": ["a"], "y": ["b"]}),
          case([{"a": "", "": "a"}], {"": ["a"], "a": [""]})],
         (".append(key)", ".insert(0, key)")),
    task("matrix-diagonal-sums",
         "For a rectangular list of rows, return the sums on diagonals with a constant row minus column. "
         "Return the sums from the top-right diagonal to the bottom-left diagonal. Empty rows give an empty list.",
         "def diagonal_sums(rows):\n    if not rows or not rows[0]:\n        return []\n"
         "    width = len(rows[0])\n    result = [0] * (len(rows) + width - 1)\n"
         "    for i, row in enumerate(rows):\n        for j, value in enumerate(row):\n"
         "            result[width - 1 + i - j] += value\n    return result\n",
         [case([[]], []), case([[[]]], []), case([[[1, 2, 3], [4, 5, 6]]], [3, 8, 6, 4]),
          case([[[-3], [7]]], [-3, 7])],
         ("+ i - j", "+ j - i")),
    task("strictly-increasing-grid-path",
         "For a nonempty rectangular integer grid, count paths from top-left to bottom-right using right and down "
         "moves, where each move must strictly increase the value. A single cell has one path.",
         "def count_increasing_paths(grid):\n    cols = len(grid[0])\n    counts = [0] * cols\n"
         "    for row, values in enumerate(grid):\n        for col, value in enumerate(values):\n"
         "            above = counts[col] if row and grid[row - 1][col] < value else 0\n"
         "            left = counts[col - 1] if col and values[col - 1] < value else 0\n"
         "            counts[col] = above + left + int(row == 0 and col == 0)\n    return counts[-1]\n",
         [case([[[7]]], 1), case([[[1, 2], [2, 3]]], 2),
          case([[[1, 3], [1, 4]]], 1), case([[[3, 2]]], 0)],
         ("grid[row - 1][col] < value", "grid[row - 1][col] <= value")),
    task("polynomial-sparse-coefficient-add",
         "Add two sparse polynomials represented by dictionaries with string exponents and integer coefficients. "
         "Return a new dictionary and omit all zero coefficients.",
         "def add_sparse(left, right):\n    result = dict(left)\n    for exponent, coefficient in right.items():\n"
         "        result[exponent] = result.get(exponent, 0) + coefficient\n"
         "    return {exponent: coefficient for exponent, coefficient in result.items() if coefficient}\n",
         [case([{"0": 2}, {"0": -2}], {}), case([{}, {"3": 0}], {}),
          case([{"2": 3}, {"1": 5, "2": 1}], {"2": 4, "1": 5}), case([{"1": -1}, {}], {"1": -1})],
         ("if coefficient}", "if coefficient >= 0}")),
    task("cyclic-index-chase",
         "Follow successor indices from the start in a valid list of indices. Return the number of distinct indices "
         "visited before the first repeat. Return zero for an empty list.",
         "def orbit_size(successors, start):\n    if not successors:\n        return 0\n"
         "    visited = set()\n    while start not in visited:\n        visited.add(start)\n"
         "        start = successors[start]\n    return len(visited)\n",
         [case([[], 0], 0), case([[1, 2, 1], 0], 3), case([[1, 2, 1], 1], 2), case([[0], 0], 1)],
         ("len(visited)", "len(visited) - 1")),
    task("stable-parity-partition",
         "Return a list with the even integers before the odd integers, preserving order in both groups.",
         "def parity_partition(values):\n    even, odd = [], []\n    for value in values:\n"
         "        (odd if value % 2 else even).append(value)\n    return even + odd\n",
         [case([[]], []), case([[3, -2, 1, 4]], [-2, 4, 3, 1]),
          case([[2, 0, 2]], [2, 0, 2]), case([[-3, 5]], [-3, 5])],
         ("even + odd", "odd + even")),
    task("weighted-middle-value",
         "Given sorted [value, positive weight] pairs, return the first value whose cumulative weight is "
         "at least half the total weight. Return None if there are no pairs.",
         "def weighted_middle(pairs):\n    total = sum(weight for _, weight in pairs)\n"
         "    cumulative = 0\n    for value, weight in pairs:\n        cumulative += weight\n"
         "        if 2 * cumulative >= total:\n            return value\n    return None\n",
         [case([[]], None), case([[[1, 2], [5, 2]]], 1), case([[[2, 1], [4, 9], [9, 1]]], 4),
          case([[[-3, 1]]], -3)],
         (">= total", "> total")),
    task("nearest-multiple-tie-down",
         "Round an integer to the nearest multiple of a positive step, choosing the smaller multiple on ties.",
         "def nearest_multiple(value, step):\n    low, remainder = divmod(value, step)\n"
         "    return (low + int(2 * remainder > step)) * step\n",
         [case([5, 2], 4), case([-5, 2], -6), case([8, 3], 9), case([0, 7], 0)],
         ("2 * remainder > step", "2 * remainder >= step")),
    task("grid-border-coordinate-list",
         "Return row-column pairs around the perimeter of a grid clockwise, starting at the top-left. "
         "Report each cell once. If either dimension is nonpositive, return an empty list.",
         "def border_cells(height, width):\n    if height <= 0 or width <= 0:\n        return []\n"
         "    result = [[0, col] for col in range(width)]\n"
         "    result.extend([row, width - 1] for row in range(1, height))\n"
         "    if height > 1:\n        result.extend([height - 1, col] for col in range(width - 2, -1, -1))\n"
         "    if width > 1:\n        result.extend([row, 0] for row in range(height - 2, 0, -1))\n"
         "    return result\n",
         [case([0, 2], []), case([1, 3], [[0, 0], [0, 1], [0, 2]]),
          case([3, 1], [[0, 0], [1, 0], [2, 0]]),
          case([2, 3], [[0, 0], [0, 1], [0, 2], [1, 2], [1, 1], [1, 0]])],
         ("if width > 1:", "if width >= 1:")),
)
