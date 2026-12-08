import os
import sys

_CAP_CACHE = {}


def cap_solve(items, W, ub):
    # Packed SWAR DP over capacities: field c holds the best value with
    # total weight <= c. Field width comes from a proven upper bound on
    # the optimum, leaving one guard bit for the parallel max. Items
    # heavier than W/2 can appear at most once in any solution, so they
    # are combined against the finished table instead of taking passes.
    F = ub.bit_length() + 1
    if F < 2:
        F = 2
    fields = W + 1
    key = (F, fields)
    ent = _CAP_CACHE.get(key)
    if ent is None:
        full = (1 << F) - 1
        ones = ((1 << (F * fields)) - 1) // full
        ent = (full, ones, ones << (F - 1), ones * full)
        if len(_CAP_CACHE) < 512:
            _CAP_CACHE[key] = ent
    full, ones, high, mask_all = ent
    gs = F - 1
    dp = 0
    big = []
    for w, v in items:
        if w + w > W:
            big.append((w, v))
            continue
        cand = ((dp + v * ones) << (w * F)) & mask_all
        ge = ((dp | high) - cand) & high
        m = ge - (ge >> gs)
        dp = cand ^ ((dp ^ cand) & m)
    ans = (dp >> (W * F)) & full
    for w, v in big:
        cand = v + ((dp >> ((W - w) * F)) & full)
        if cand > ans:
            ans = cand
    return ans


def frac_ub(items, W):
    # Fractional-knapsack upper bound on the optimum. Density order uses
    # a 64-bit scaled key; the ordering error is below 2^-64 in density,
    # worth far less than the ceiling slack added on the split item, so
    # the bound never undershoots the true optimum.
    keyed = [(((v << 64) // w), w, v) for w, v in items]
    keyed.sort(reverse=True)
    ub = 0
    rem = W
    for _, w, v in keyed:
        if w <= rem:
            ub += v
            rem -= w
        else:
            ub += (rem * v + w - 1) // w
            break
    return ub


def trim_by(by, W):
    # Per weight, at most W//w copies can ever be taken; keep the most
    # valuable ones. Preserves the optimum of the capacity DP.
    out = []
    for w, lst in by.items():
        k = W // w
        if len(lst) > k:
            lst.sort(reverse=True)
            del lst[k:]
        out.extend((w, v) for v in lst)
    return out


def choose(n, W, tot_v):
    cap_bits = (W + 1) * (tot_v.bit_length() + 1)
    val_bits = (tot_v + 1) * ((W + 1).bit_length() + 2)
    best = None
    choice = -1
    if cap_bits <= 96000000:
        best = n * (cap_bits // 30 + 1) * 12
        choice = 0
    if val_bits <= 96000000:
        c = n * (val_bits // 30 + 1) * 7
        if best is None or c < best:
            best = c
            choice = 1
    if n <= 34:
        c = (1 << ((n + 1) // 2)) * 160
        if best is None or c < best:
            best = c
            choice = 2
    return choice, cap_bits


def solve_case(ws, vs, W, all_usable):
    if len(ws) <= 64:
        items = []
        tot_w = 0
        tot_v = 0
        if all_usable:
            for w, v in zip(ws, vs):
                if v > 0:
                    items.append((w, v))
                    tot_w += w
                    tot_v += v
        else:
            for w, v in zip(ws, vs):
                if w <= W and v > 0:
                    items.append((w, v))
                    tot_w += w
                    tot_v += v
        if not items or tot_w <= W:
            return tot_v
        choice, cap_bits = choose(len(items), W, tot_v)
        if choice == 2:
            return mitm_solve(items, W, tot_v)
        if choice == 1:
            return val_solve(items, W, tot_v)
        if choice == 0:
            ub = frac_ub(items, W) if cap_bits > 8192 else tot_v
            return cap_solve(items, W, ub)
        return pareto_solve(items, W)
    by = {}
    tot_w = 0
    tot_v = 0
    n = 0
    if all_usable:
        for w, v in zip(ws, vs):
            if v > 0:
                try:
                    by[w].append(v)
                except KeyError:
                    by[w] = [v]
                tot_w += w
                tot_v += v
                n += 1
    else:
        for w, v in zip(ws, vs):
            if w <= W and v > 0:
                try:
                    by[w].append(v)
                except KeyError:
                    by[w] = [v]
                tot_w += w
                tot_v += v
                n += 1
    if n == 0 or tot_w <= W:
        return tot_v
    choice, cap_bits = choose(n, W, tot_v)
    if choice == 0:
        items = trim_by(by, W)
        ub = frac_ub(items, W) if cap_bits > 8192 else tot_v
        return cap_solve(items, W, ub)
    items = [(w, v) for w, lst in by.items() for v in lst]
    if choice == 2:
        return mitm_solve(items, W, tot_v)
    if choice == 1:
        return val_solve(items, W, tot_v)
    return pareto_solve(items, W)


def val_solve(items, W, tot_v):
    # Packed SWAR DP over values: field x holds the least weight that
    # achieves value x (INF when unreachable). Fields grow with the
    # running value sum, items taken in ascending value order, and the
    # answer is read off with one parallel compare.
    F = W.bit_length() + 2
    if F < 4:
        F = 4
    full = (1 << F) - 1
    inf = 1 << (F - 2)
    gs = F - 1
    pairs = [(v, w) for w, v in items]
    pairs.sort()
    ones = 1
    high = 1 << gs
    mask_all = full
    dp = 0
    S = 0
    ov_cache = {}
    i = 0
    npairs = len(pairs)
    while i < npairs:
        v = pairs[i][0]
        j = i + 1
        while j < npairs and pairs[j][0] == v:
            j += 1
        grow = v * (j - i)
        ov = ov_cache.get(grow)
        if ov is None:
            ov = ((1 << (F * grow)) - 1) // full
            ov_cache[grow] = ov
        sh = F * (S + 1)
        ones += ov << sh
        dp |= (inf * ov) << sh
        S += grow
        high = ones << gs
        mask_all = ones * full
        lowv = ov_cache.get(v)
        if lowv is None:
            lowv = ((1 << (F * v)) - 1) // full
            ov_cache[v] = lowv
        low = inf * lowv
        vF = v * F
        for k in range(i, j):
            w = pairs[k][1]
            cand = ((dp + w * ones) << vF) & mask_all
            cand |= low
            ge = ((dp | high) - cand) & high
            m = ge - (ge >> gs)
            dp = dp ^ ((dp ^ cand) & m)
        i = j
    u = ((W * ones) | high) - dp
    bits = (u & high) >> gs
    return (bits.bit_length() - 1) // F


def mitm_solve(items, W, tot_v):
    # Meet in the middle: subset sums packed as single ints
    # (weight << vbits | value), each half kept on its Pareto frontier
    # after every item, combined with a two-pointer sweep.
    vb = tot_v.bit_length()
    vmask = (1 << vb) - 1
    limit = (W << vb) | vmask

    def frontier(part):
        part = sorted(part)
        subs = [0]
        for w, v in part:
            add = (w << vb) | v
            subs += [t for s in subs if (t := s + add) <= limit]
            subs.sort()
            out = []
            best = -1
            ap = out.append
            vm = vmask
            for s in subs:
                y = s & vm
                if y > best:
                    if out and (out[-1] >> vb) == (s >> vb):
                        out[-1] = s
                    else:
                        ap(s)
                    best = y
            subs = out
        ws = [s >> vb for s in subs]
        vs = [s & vmask for s in subs]
        return ws, vs

    h = len(items) // 2
    aw, av = frontier(items[:h])
    bw, bv = frontier(items[h:])
    ans = 0
    i = 0
    la = len(aw)
    for j in range(len(bw) - 1, -1, -1):
        lim = W - bw[j]
        while i < la and aw[i] <= lim:
            i += 1
        tot = bv[j] + av[i - 1]
        if tot > ans:
            ans = tot
    return ans


def pareto_solve(items, W):
    # Sparse exact DP over nondominated (weight, value) pairs; the
    # fallback for shapes where neither dense DP fits the bit budget.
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
    ap = out.append
    for _ in range(t):
        n = nums[i]
        W = nums[i + 1]
        i += 2
        if n == 0 or W == 0:
            i += 2 * n
            ap("0")
            continue
        ws = nums[i:i + 2 * n:2]
        vs = nums[i + 1:i + 2 * n:2]
        i += 2 * n
        if max(ws) <= W:
            if sum(ws) <= W:
                ap(str(sum(vs)))
                continue
            ap(str(solve_case(ws, vs, W, True)))
        else:
            ap(str(solve_case(ws, vs, W, False)))
    os.makedirs(dst, exist_ok=True)
    stem = name.rsplit(".", 1)[0]
    with open(os.path.join(dst, stem + ".out"), "wb") as fh:
        fh.write(("\n".join(out) + "\n").encode())


if __name__ == "__main__":
    main()
