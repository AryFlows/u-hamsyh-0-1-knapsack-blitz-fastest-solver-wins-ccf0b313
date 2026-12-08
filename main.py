import os
import sys
from array import array
from bisect import bisect_right


def cap_dp(items, W, tot_v):
    # Packed SWAR DP over capacities: field c holds the best value with
    # total weight <= c. Field width leaves a guard bit for the max trick.
    F = tot_v.bit_length() + 2
    if F < 8:
        F = 8
    fields = W + 1
    full = (1 << F) - 1
    ones = ((1 << (F * fields)) - 1) // full
    high = ones << (F - 1)
    mask_all = (1 << (F * fields)) - 1
    dp = 0
    for w, v in items:
        cand = ((dp + v * ones) << (w * F)) & mask_all
        t = (dp | high) - cand
        m = ((t & high) >> (F - 1)) * full
        dp = (dp & m) | (cand & ~m)
    return (dp >> (W * F)) & full


def val_dp(items, W, tot_v):
    # Packed SWAR DP over values: field x holds the least weight that
    # achieves value x (INF when unreachable). Answer is the largest x
    # whose weight fits in W.
    F = 64
    fields = tot_v + 1
    full = (1 << F) - 1
    ones = ((1 << (F * fields)) - 1) // full
    high = ones << (F - 1)
    mask_all = (1 << (F * fields)) - 1
    inf = 1 << 62
    inf_ones = inf * ones
    dp = inf_ones - inf
    for w, v in items:
        cand = ((dp + w * ones) << (v * F)) & mask_all
        cand |= inf_ones & ((1 << (v * F)) - 1)
        t = (dp | high) - cand
        m = ((t & high) >> (F - 1)) * full
        dp = (cand & m) | (dp & ~m)
    raw = dp.to_bytes(fields * 8, "little")
    arr = array("Q")
    arr.frombytes(raw)
    for x in range(tot_v, -1, -1):
        if arr[x] <= W:
            return x
    return 0


def mitm(items, W):
    half = len(items) // 2
    a_items = items[:half]
    b_items = items[half:]
    subs = [(0, 0)]
    for w, v in a_items:
        subs += [(x + w, y + v) for x, y in subs if x + w <= W]
    subs.sort(key=lambda p: (p[0], -p[1]))
    ws = []
    vs = []
    best = -1
    for x, y in subs:
        if y > best:
            ws.append(x)
            vs.append(y)
            best = y
    subs = [(0, 0)]
    for w, v in b_items:
        subs += [(x + w, y + v) for x, y in subs if x + w <= W]
    ans = 0
    for x, y in subs:
        i = bisect_right(ws, W - x) - 1
        tot = y + vs[i]
        if tot > ans:
            ans = tot
    return ans


def solve_case(items, W, tot_w, tot_v):
    if tot_w <= W:
        return tot_v
    n = len(items)
    cap_cost = n * (W + 1) * (tot_v.bit_length() + 2)
    val_cost = n * (tot_v + 1) * 64
    mitm_cost = (1 << ((n + 1) // 2)) * 512 if n <= 34 else None
    if mitm_cost is not None and mitm_cost <= cap_cost and mitm_cost <= val_cost:
        return mitm(items, W)
    if cap_cost <= val_cost:
        # Per weight, at most W//w copies can ever be taken; keep the
        # most valuable ones.
        if n > 64:
            by_w = {}
            for w, v in items:
                by_w.setdefault(w, []).append(v)
            trimmed = []
            for w, vs in by_w.items():
                k = W // w
                if len(vs) > k:
                    vs.sort(reverse=True)
                    vs = vs[:k]
                trimmed.extend((w, v) for v in vs)
            items = trimmed
        return cap_dp(items, W, tot_v)
    return val_dp(items, W, tot_v)


def main():
    src = "/input"
    dst = "/output"
    if len(sys.argv) > 2:
        src = sys.argv[1]
        dst = sys.argv[2]
    name = os.listdir(src)[0]
    with open(os.path.join(src, name), "rb") as fh:
        data = fh.read()
    it = iter(map(int, data.split()))
    t = next(it, 0)
    out = []
    for _ in range(t):
        n = next(it)
        W = next(it)
        items = []
        tot_w = 0
        tot_v = 0
        for _ in range(n):
            w = next(it)
            v = next(it)
            if w <= W and v > 0:
                items.append((w, v))
                tot_w += w
                tot_v += v
        out.append(str(solve_case(items, W, tot_w, tot_v)))
    os.makedirs(dst, exist_ok=True)
    stem = name.rsplit(".", 1)[0]
    with open(os.path.join(dst, stem + ".out"), "wb") as fh:
        fh.write(("\n".join(out) + "\n").encode())


if __name__ == "__main__":
    main()
