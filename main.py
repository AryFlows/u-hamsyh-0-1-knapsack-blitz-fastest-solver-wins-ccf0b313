import os
import sys


def cap_dp(items, W, tot_v):
    # Packed SWAR DP over capacities: field c holds the best value with
    # total weight <= c. Field width leaves a guard bit for the max trick.
    F = tot_v.bit_length() + 1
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


def val_dp(items, W, tot_v, tot_w):
    # Packed SWAR DP over values: field x holds the least weight that
    # achieves value x (INF when unreachable). Answer is the largest x
    # whose weight fits in W.
    F = tot_w.bit_length() + 3
    if F < 8:
        F = 8
    fields = tot_v + 1
    full = (1 << F) - 1
    ones = ((1 << (F * fields)) - 1) // full
    high = ones << (F - 1)
    mask_all = (1 << (F * fields)) - 1
    inf = 1 << (F - 2)
    inf_ones = inf * ones
    dp = inf_ones - inf
    low_cache = {}
    for w, v in items:
        cand = ((dp + w * ones) << (v * F)) & mask_all
        low = low_cache.get(v)
        if low is None:
            low = inf_ones & ((1 << (v * F)) - 1)
            low_cache[v] = low
        cand |= low
        t = (dp | high) - cand
        m = ((t & high) >> (F - 1)) * full
        dp = (cand & m) | (dp & ~m)
    raw = dp.to_bytes((fields * F + 7) // 8, "little")
    out = 0
    for x in range(tot_v, -1, -1):
        bit = x * F
        chunk = int.from_bytes(raw[bit // 8:bit // 8 + 16], "little")
        if ((chunk >> (bit % 8)) & full) <= W:
            out = x
            break
    return out


def mitm(items, W):
    # Subsets packed into single ints (weight << vbits | value) so the
    # enumeration and sort run on plain ints; both halves are pruned to
    # their Pareto frontier and combined with a two-pointer sweep.
    tot_v = 0
    for _, v in items:
        tot_v += v
    vb = tot_v.bit_length()
    vmask = (1 << vb) - 1

    def frontier(part):
        subs = [0]
        limit = (W << vb) | vmask
        for w, v in part:
            add = (w << vb) | v
            subs += [t for s in subs if (t := s + add) <= limit]
        subs.sort()
        ws = []
        vs = []
        best = -1
        for s in subs:
            y = s & vmask
            if y > best:
                ws.append(s >> vb)
                vs.append(y)
                best = y
        return ws, vs

    half = len(items) // 2
    aw, av = frontier(items[:half])
    bw, bv = frontier(items[half:])
    ans = 0
    i = 0
    la = len(aw)
    for j in range(len(bw) - 1, -1, -1):
        limit = W - bw[j]
        while i < la and aw[i] <= limit:
            i += 1
        tot = bv[j] + av[i - 1]
        if tot > ans:
            ans = tot
    return ans


def pareto_dp(items, W):
    # Sparse exact DP: keep only nondominated (weight, value) pairs.
    # Fallback for shapes where neither dense DP fits in memory.
    ws = [0]
    vs = [0]
    for w, v in items:
        nws = []
        nvs = []
        i = 0
        j = 0
        la = len(ws)
        best = -1
        while i < la or j < la:
            if j >= la or (i < la and ws[i] <= ws[j] + w):
                x = ws[i]
                y = vs[i]
                i += 1
            else:
                x = ws[j] + w
                y = vs[j] + v
                j += 1
                if x > W:
                    continue
            if y > best:
                nws.append(x)
                nvs.append(y)
                best = y
        ws = nws
        vs = nvs
    return vs[-1]


def solve_case(items, W, tot_w, tot_v):
    if tot_w <= W:
        return tot_v
    n = len(items)
    cap_cost = n * (W + 1) * (tot_v.bit_length() + 1)
    val_cost = n * (tot_v + 1) * (tot_w.bit_length() + 3)
    mitm_cost = (1 << ((n + 1) // 2)) * 512 if n <= 34 else None
    opts = []
    if W <= 3000000:
        opts.append((cap_cost, 0))
    if tot_v <= 3000000:
        opts.append((val_cost, 1))
    if mitm_cost is not None:
        opts.append((mitm_cost, 2))
    if not opts:
        return pareto_dp(items, W)
    choice = min(opts)[1]
    if choice == 2:
        return mitm(items, W)
    if choice == 0:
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
    return val_dp(items, W, tot_v, tot_w)


def main():
    src = "/input"
    dst = "/output"
    if len(sys.argv) > 2:
        src = sys.argv[1]
        dst = sys.argv[2]
    name = os.listdir(src)[0]
    with open(os.path.join(src, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    t = nums[0] if nums else 0
    i = 1
    out = []
    for _ in range(t):
        n = nums[i]
        W = nums[i + 1]
        i += 2
        seg = nums[i:i + 2 * n]
        i += 2 * n
        items = [(w, v) for w, v in zip(seg[0::2], seg[1::2]) if w <= W and v > 0]
        tot_w = 0
        tot_v = 0
        for w, v in items:
            tot_w += w
            tot_v += v
        out.append(str(solve_case(items, W, tot_w, tot_v)))
    os.makedirs(dst, exist_ok=True)
    stem = name.rsplit(".", 1)[0]
    with open(os.path.join(dst, stem + ".out"), "wb") as fh:
        fh.write(("\n".join(out) + "\n").encode())


if __name__ == "__main__":
    main()
