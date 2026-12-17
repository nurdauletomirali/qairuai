"""Практикалық жұмыс №1: алгоритмдерді талдау және тексеру."""
from timeit import repeat
from statistics import median
import tracemalloc
import platform
import sys


def count_positive(a):
    count = 0
    for x in a:
        if x > 0:
            count += 1
    return count


def algorithm_a(n):
    return n + 1


def algorithm_b(n):
    count = 0
    i = 1
    while i < n:
        i *= 2
        count += 1
    return count


def algorithm_c(n):
    count = 0
    for _ in range(n):
        count += 1
    return count


def algorithm_d(n):
    count = 0
    for _ in range(n):
        for _ in range(n):
            count += 1
    return count


def baseline(a):
    deviations = []
    for x in a:
        deviations.append(abs(x - 10))
    return sum(deviations)


def improved(a):
    total = 0
    for x in a:
        total += abs(x - 10)
    return total


def measure_time(func, n, number):
    times = repeat(lambda: func(n), repeat=3, number=number)
    return min(times) / number * 1_000_000


def measure_memory(func, a):
    tracemalloc.start()
    try:
        func(a)
        _, peak = tracemalloc.get_traced_memory()
        return peak
    finally:
        tracemalloc.stop()


def check(label, actual, expected):
    status = "OK" if actual == expected else "ҚАТЕ"
    print(f"{status}: {label}: нақты={actual}, күтілетін={expected}")
    if actual != expected:
        raise AssertionError(label)


def main():
    print(f"Python: {sys.version.split()[0]}")
    print(f"ОЖ: {platform.platform()}")
    print("Орта: Python 3 терминалы; өлшем бірлігі: мкс және байт")

    print("\n1-тапсырма: count_positive тестілері")
    check("берілген тізім", count_positive([-3, 5, 0, 7, -2, 4]), 3)
    check("бос тізім", count_positive([]), 0)
    check("тек теріс/нөл", count_positive([-4, -1, 0]), 0)
    check("аралас", count_positive([2, -3, 7, 0, 5]), 3)

    print("\n2-тапсырма: қайтарылатын мәндер")
    algorithms = [
        ("A", algorithm_a, 13),
        ("B", algorithm_b, 4),
        ("C", algorithm_c, 12),
        ("D", algorithm_d, 144),
    ]
    for name, fn, expected in algorithms:
        check(f"{name}, n=12", fn(12), expected)
    check("B, n=100", algorithm_b(100), 7)

    print(
        "\n2-тапсырма: timeit өлшеулері "
        "(мкс/шақыру; әр n үшін 3 бөлек repeat нәтижесінің медианасы)"
    )
    funcs = {
        "A": (algorithm_a, 1000),
        "B": (algorithm_b, 1000),
        "C": (algorithm_c, 100),
        "D": (algorithm_d, 5),
    }
    times = {}
    for name, (fn, number) in funcs.items():
        times[name] = {
            n: median(
                measure_time(fn, n, number)
                for _ in range(3)
            )
            for n in (100, 200, 400)
        }

    print("Алгоритм | n=100 | n=200 | n=400 | t400/t200")
    for name, values in times.items():
        ratio = values[400] / values[200]
        print(
            f"{name} | {values[100]:.3f} | {values[200]:.3f} "
            f"| {values[400]:.3f} | {ratio:.3f}"
        )

    print("\n3-тапсырма: baseline/improved тестілері")
    datasets = [
        ([8, 13, 10, 6], 9),
        ([], 0),
        ([10, 5, -2], 17),
    ]
    for a, expected in datasets:
        check(f"baseline({a})", baseline(a), expected)
        check(f"improved({a})", improved(a), expected)
        check(
            f"нәтижелер тең ({a})",
            baseline(a),
            improved(a),
        )

    print("\n3-тапсырма: tracemalloc peak (байт)")
    print("n | baseline | improved")
    for n in (1000, 10000):
        a = list(range(n))
        b_peak = measure_memory(baseline, a)
        i_peak = measure_memory(improved, a)
        print(f"{n} | {b_peak} | {i_peak}")


if __name__ == "__main__":
    main()
