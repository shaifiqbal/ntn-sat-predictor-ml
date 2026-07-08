"""
A denser test constellation used to exercise the multi-satellite
scheduler where satellites are actually visible at the same time.

These 18 entries use real orbital mechanics (via the same base TLE as
Week 2/3 tests) arranged into 3 orbital planes with 6 closely-phased
satellites each - like a simplified Starlink "train". Closely spaced
mean anomalies in the same plane mean more than one satellite is above
the horizon at once, which is exactly the situation a scheduler has to
handle and the sparse single-satellite test fixtures could not create.

As with the other test fixtures, these are synthetic arrangements for
testing the logic, not a claim about real distinct catalogued objects.
The live tool always uses real Celestrak data.
"""


def _checksum(line: str) -> int:
    total = 0
    for ch in line:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return total % 10


def _make_dense_constellation():
    base1 = "1 57912U 23146X   24099.49439401  .00006757  00000+0  51475-3 0  999"
    l2_template = "2 57912  53.0000 {raan:>8} 0001420  90.0000 {ma:>8} 15.05000000 3174"
    sats = []
    index = 0
    for raan in ["40.0000", "80.0000", "120.0000"]:
        for k in range(6):
            ma = f"{k * 10.0:.4f}"
            index += 1
            l1 = base1 + str(_checksum(base1))
            l2_body = l2_template.format(raan=raan, ma=ma)
            l2 = l2_body + str(_checksum(l2_body))
            sats.append((f"DENSE-SAT-{index:02d}", l1, l2))
    return sats


DENSE_CONSTELLATION = _make_dense_constellation()
