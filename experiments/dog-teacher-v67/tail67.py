"""Optional final one-second check, separate from all regular-grid metrics."""

import math

RATE = 16000
STEP = 8000


def count(n):
    if n <= 0:
        raise ValueError("empty audio")
    return max(1, 1 + (n - RATE) // STEP)


def extension(n, cover):
    if n <= RATE or not cover or n % STEP == 0:
        return 0
    # Whole last ten seconds, or the largest half-second multiple available.
    return min(10 * RATE, n - n % STEP)


def manifest(signal, cover):
    n = len(signal)
    count(n)
    data = [("input.wav", signal)]
    m = extension(n, cover)
    if m:
        data.append(("tail.wav", signal[-m:]))
    return data


def output(n, values, cover):
    m = extension(n, cover)
    k = count(n)
    if len(values) != k + (count(m) if m else 0):
        raise ValueError("prediction grid")

    def row(start, end, v):
        z = float(v)
        if not math.isfinite(z):
            raise ValueError("nonfinite score")
        return dict(start=start / RATE, end=end / RATE, margin=z, detected=z >= 0)

    rows = [row(i * STEP, min(n, i * STEP + RATE), values[i]) for i in range(k)]
    if m:
        extra = row(n - RATE, n, values[-1])
        extra["tail"] = True
        rows.append(extra)
    return rows


def test():
    for n in [
        1,
        6560,
        15999,
        16000,
        16001,
        23999,
        24000,
        24001,
        159999,
        160000,
        160001,
        167999,
        168000,
        197920,
        1234567,
    ]:
        x = range(n)
        basic = output(n, range(count(n)), False)
        for cover in (False, True):
            data = manifest(x, cover)
            length = sum(count(len(a)) for _, a in data)
            rows = output(n, range(length), cover)
            assert rows[: len(basic)] == basic
            assert all(
                a["start"] < b["start"] <= a["end"] for a, b in zip(rows, rows[1:])
            )
            if cover:
                assert rows[-1]["end"] == n / RATE
            if len(rows) > len(basic):
                assert cover and len(rows) == len(basic) + 1 and len(data) == 2
                assert data[-1][1][-1] == n - 1 and rows[-1]["margin"] == length - 1
                assert n - RATE == data[-1][1][-RATE]
                assert rows[-1]["tail"]
    for n in (-1, 0):
        try:
            count(n)
        except ValueError:
            continue
        raise AssertionError(n)
    print("tail coverage ok")


if __name__ == "__main__":
    test()
