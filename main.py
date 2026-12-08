import os
import sys
from itertools import accumulate

_INF = float("inf")
_pattern_cache = {}


def _patterns(width, fields):
    # Repeated field patterns for the SWAR max: per-field ones, guard
    # bits and the all-fields mask, cached per (width, field count).
    key = (width, fields)
    got = _pattern_cache.get(key)
    if got is None:
        full = (1 << width) - 1
        ones = ((1 << (width * fields)) - 1) // full
        got = (full, ones, ones << (width - 1), ones * full)
        if len(_pattern_cache) < 1024:
            _pattern_cache[key] = got
    return got


def _trim(items, W):
    # A feasible packing holds at most W // w items of weight w, so
    # for each weight only the highest-value W // w items can appear
    # in an optimal packing; the rest are dropped.
    if W <= 8192:
        buckets = [[] for _ in range(W + 1)]
        for w, v in items:
            buckets[w].append(v)
        kept = []
        for w in range(1, W + 1):
            values = buckets[w]
            room = W // w
            if len(values) > room:
                values.sort(reverse=True)
                del values[room:]
            kept.extend((w, v) for v in values)
        return kept
    groups = {}
    for w, v in items:
        group = groups.get(w)
        if group is None:
            groups[w] = [v]
        else:
            group.append(v)
    kept = []
    for w, values in groups.items():
        room = W // w
        if len(values) > room:
            values.sort(reverse=True)
            del values[room:]
        kept.extend((w, v) for v in values)
    return kept


def cap_solve(items, W, ub):
    # SWAR DP over capacities. Field c of the packed integer holds the
    # best value reachable with weight at most c; the field width comes
    # from a proven upper bound on the optimum plus one guard bit.
    # Items are processed lightest-first and the packed word is masked
    # down to the capacities reachable so far, so early passes run on
    # narrower integers. Items heavier than W/2 fit at most once and
    # are combined against the finished table instead of taking passes.
    if W > 0 and len(items) > W * (W.bit_length() + 1):
        items = _trim(items, W)
    width = ub.bit_length() + 1
    if width < 2:
        width = 2
    full, ones, high, mask_all = _patterns(width, W + 1)
    shift_guard = width - 1
    ordered = sorted(items) if W > 256 else items
    table = 0
    heavy = []
    if W > 256:
        # Truncated passes: the table only carries fields up to the
        # weight reachable so far. Fields past that point would read
        # as the reachable field's value (best value is monotone in
        # capacity), so each pass first fills them with it.
        reach = 0
        ones_now = ones & ((1 << width) - 1)
        masks = {0: (ones_now, ones_now << shift_guard, (1 << width) - 1)}
        for w, v in ordered:
            if w + w > W:
                heavy.append((w, v))
                continue
            grown = reach + w
            if grown > W:
                grown = W
            trio = masks.get(grown)
            if trio is None:
                m = (1 << (width * (grown + 1))) - 1
                o = ones & m
                trio = (o, o << shift_guard, m)
                masks[grown] = trio
            ones_next, high_next, mask_next = trio
            edge = (table >> (reach * width)) & full
            filled = table | (edge * (ones_next - ones_now))
            cand = ((table + v * ones_now) << (w * width)) & mask_next
            ge = ((filled | high_next) - cand) & high_next
            sel = ge - (ge >> shift_guard)
            table = cand ^ ((filled ^ cand) & sel)
            reach = grown
            ones_now = ones_next
        top = reach
    else:
        top = W
        for w, v in ordered:
            if w + w > W:
                heavy.append((w, v))
                continue
            cand = ((table + v * ones) << (w * width)) & mask_all
            ge = ((table | high) - cand) & high
            sel = ge - (ge >> shift_guard)
            table = cand ^ ((table ^ cand) & sel)
    answer = (table >> (top * width)) & full
    for w, v in heavy:
        room = W - w
        if room > top:
            room = top
        cand = v + ((table >> (room * width)) & full)
        if cand > answer:
            answer = cand
    return answer


def lagrangian_bound(items, W):
    # Exact upper bound on the optimum from the Lagrangian relaxation
    # at the break density of the fractional knapsack. The density
    # order only picks the multiplier; the bound itself is integer
    # arithmetic and valid for any multiplier, so float ordering can
    # never make it undershoot. Returns (bound_times_wb, wb, order)
    # where order is the density-sorted item list.
    order = sorted(items, key=lambda p: p[1] / p[0], reverse=True)
    room = W
    wb = vb = 0
    for w, v in order:
        if w <= room:
            room -= w
        else:
            wb, vb = w, v
            break
    if wb == 0:
        return None, 0, 0, order
    bound_w = vb * W
    for w, v in order:
        r = v * wb - vb * w
        if r > 0:
            bound_w += r
    return bound_w, wb, vb, order


def upper_bound(items, W):
    bound_w, wb, _, _ = lagrangian_bound(items, W)
    if bound_w is None:
        return sum(v for _, v in items)
    return (bound_w + wb - 1) // wb


def val_solve(items, W, tot_v):
    # SWAR DP over values: field x holds the least weight achieving
    # value x, INF when unreachable. Fields are added in value-group
    # chunks as the running value sum grows; the answer comes from one
    # parallel compare against W at the end.
    width = W.bit_length() + 2
    if width < 4:
        width = 4
    full = (1 << width) - 1
    inf = 1 << (width - 2)
    guard = width - 1
    by_value = sorted((v, w) for w, v in items)
    ones = 1
    high = 1 << guard
    mask_all = full
    table = 0
    reached = 0
    blocks = {}
    i = 0
    count = len(by_value)
    while i < count:
        v = by_value[i][0]
        j = i + 1
        while j < count and by_value[j][0] == v:
            j += 1
        grow = v * (j - i)
        block = blocks.get(grow)
        if block is None:
            block = ((1 << (width * grow)) - 1) // full
            blocks[grow] = block
        at = width * (reached + 1)
        ones += block << at
        table |= (inf * block) << at
        reached += grow
        high = ones << guard
        mask_all = ones * full
        low_block = blocks.get(v)
        if low_block is None:
            low_block = ((1 << (width * v)) - 1) // full
            blocks[v] = low_block
        low = inf * low_block
        step = v * width
        for k in range(i, j):
            w = by_value[k][1]
            cand = ((table + w * ones) << step) & mask_all
            cand |= low
            ge = ((table | high) - cand) & high
            sel = ge - (ge >> guard)
            table = table ^ ((table ^ cand) & sel)
        i = j
    diff = ((W * ones) | high) - table
    bits = (diff & high) >> guard
    return (bits.bit_length() - 1) // width


def _prune(subs, vbits, vmask):
    # subs is sorted by packed (weight, value). Keep the nondominated
    # entries: value a new strict maximum, and the last of its weight.
    vals = [s & vmask for s in subs]
    runmax = list(accumulate(vals, max))
    kept = [s for s, v, rm, pm in zip(subs, vals, runmax, [-1] + runmax)
            if v == rm and rm > pm]
    return [s for s, t in zip(kept, kept[1:] + [None])
            if t is None or (t >> vbits) != (s >> vbits)]


def mitm_solve(items, W, tot_v):
    # Meet in the middle: subset sums packed as single ints
    # (weight << vbits | value), each half held on its Pareto frontier
    # after every item, combined with a two-pointer sweep.
    vbits = tot_v.bit_length()
    vmask = (1 << vbits) - 1
    limit = (W << vbits) | vmask

    def frontier(part):
        subs = [0]
        for w, v in sorted(part):
            add = (w << vbits) | v
            subs += [t for s in subs if (t := s + add) <= limit]
            subs.sort()
            out = []
            best = -1
            lastw = -1
            ap = out.append
            vm = vmask
            b = vbits
            for s in subs:
                y = s & vm
                if y > best:
                    sw = s >> b
                    if sw == lastw:
                        out[-1] = s
                    else:
                        ap(s)
                        lastw = sw
                    best = y
            subs = out
        return [s >> vbits for s in subs], [s & vmask for s in subs]

    half = len(items) // 2
    aw, av = frontier(items[:half])
    bw, bv = frontier(items[half:])
    answer = 0
    i = 0
    span = len(aw)
    for j in range(len(bw) - 1, -1, -1):
        room = W - bw[j]
        while i < span and aw[i] <= room:
            i += 1
        tot = bv[j] + av[i - 1]
        if tot > answer:
            answer = tot
    return answer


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
        span = len(ws)
        best = -1
        while i < span or j < span:
            if j >= span or (i < span and ws[i] <= ws[j] + w):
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


def _cap_cost(n, W, tot_v):
    bits = (W + 1) * (tot_v.bit_length() + 1)
    if bits > 96000000:
        return _INF
    passes = n
    bound = W * (W.bit_length() + 1)
    if bound < passes:
        passes = bound
    return passes * (bits // 30 * 12 + 250)


def _val_cost(n, W, tot_v):
    bits = (tot_v + 1) * ((W + 1).bit_length() + 2)
    if bits > 96000000:
        return _INF
    return n * (bits // 30 * 7 + 250)


def _mitm_cost(n):
    if n > 34:
        return _INF
    return (1 << ((n + 1) // 2)) * 220


def _best_method(n, W, tot_v):
    cap = _cap_cost(n, W, tot_v)
    val = _val_cost(n, W, tot_v)
    mitm = _mitm_cost(n)
    if cap <= val and cap <= mitm:
        return 0, cap
    if val <= mitm:
        return 1, val
    return 2, mitm


def _run_method(choice, items, W, tot_v, ub_hint=None):
    if choice == 0:
        bits = (W + 1) * (tot_v.bit_length() + 1)
        if ub_hint is not None:
            ub = ub_hint
        elif bits > 8192:
            ub = upper_bound(items, W)
        else:
            ub = tot_v
        return cap_solve(items, W, ub)
    if choice == 1:
        return val_solve(items, W, tot_v)
    if choice == 2:
        return mitm_solve(items, W, tot_v)
    return pareto_solve(items, W)


def _core_attempt(items, W, tot_v, full_cost, depth):
    # LP core reduction: items whose reduced profit clears the
    # bound-versus-incumbent gap are fixed to their LP state (the
    # Lagrangian bound proves no optimum flips them); the rest form a
    # small core solved exactly. Returns the answer, or None when the
    # core route does not look cheaper than the full solve.
    bound_w, wb, vb, order = lagrangian_bound(items, W)
    if bound_w is None:
        return tot_v
    room = W
    incumbent = 0
    for w, v in order:
        if w <= room:
            room -= w
            incumbent += v
    gap_w = bound_w - incumbent * wb
    fixed_w = 0
    fixed_v = 0
    core = []
    for w, v in order:
        r = v * wb - vb * w
        if r > gap_w:
            fixed_w += w
            fixed_v += v
        elif r >= -gap_w:
            core.append((w, v))
    if not core:
        return fixed_v
    room_left = W - fixed_w
    core = [(w, v) for w, v in core if w <= room_left]
    if not core:
        return fixed_v
    core_v = sum(v for _, v in core)
    choice, core_cost = _best_method(len(core), room_left, core_v)
    # Demand a clear estimated saving: a core that barely shrinks the
    # problem can solve slower than the full instance (its items are
    # the near-tied middle, the hardest slice for every method).
    if core_cost * 4 >= full_cost * 3:
        return None
    ub_hint = bound_w // wb - fixed_v
    if choice == 0 and depth < 2 and len(core) >= 20:
        deeper = _core_attempt(core, room_left, core_v, core_cost, depth + 1)
        if deeper is not None:
            return fixed_v + deeper
    return fixed_v + _run_method(choice, core, room_left, core_v, ub_hint)


def _trim_by(by, W):
    # Trim straight from the weight-grouped form solve_case builds
    # for large cases, without regrouping the items first.
    kept = []
    for w, values in by.items():
        room = W // w
        if len(values) > room:
            values.sort(reverse=True)
            del values[room:]
        kept.extend((w, v) for v in values)
    return kept


def dispatch(items, W, tot_v, depth=0, by=None):
    if items is None:
        n = sum(map(len, by.values()))
    else:
        n = len(items)
    if W <= 256 and n <= 64:
        # Small tables are always cheapest by capacity DP; skip the
        # estimator and the core gate entirely.
        if items is None:
            items = [(w, v) for w, lst in by.items() for v in lst]
        return cap_solve(items, W, tot_v)
    choice, full_cost = _best_method(n, W, tot_v)
    if choice == 0 and by is not None and full_cost != _INF:
        overhead = n * (40 * n.bit_length() + 300)
        if full_cost <= 80000 or full_cost <= 3 * overhead:
            # Capacity DP with no core attempt: trim directly from
            # the grouped form the caller already built.
            trimmed = _trim_by(by, W)
            ub = upper_bound(trimmed, W) if len(trimmed) <= 3000 else tot_v
            return cap_solve(trimmed, W, ub)
    if items is None:
        items = [(w, v) for w, lst in by.items() for v in lst]
    if full_cost == _INF:
        return pareto_solve(items, W)
    if n >= 20 and full_cost > 80000:
        overhead = n * (40 * n.bit_length() + 300)
        if full_cost > 3 * overhead:
            got = _core_attempt(items, W, tot_v, full_cost, depth)
            if got is not None:
                return got
    return _run_method(choice, items, W, tot_v)


def solve_case(ws, vs, W, all_usable, tot_w=None, tot_v=None):
    if len(ws) > 2000:
        # Large cases group values by weight in the same pass that
        # filters them, so the capacity DP can trim without ever
        # regrouping twenty thousand items.
        by = {}
        tot_w = 0
        tot_v = 0
        if all_usable:
            for w, v in zip(ws, vs):
                if v > 0:
                    try:
                        by[w].append(v)
                    except KeyError:
                        by[w] = [v]
                    tot_w += w
                    tot_v += v
        else:
            for w, v in zip(ws, vs):
                if w <= W and v > 0:
                    try:
                        by[w].append(v)
                    except KeyError:
                        by[w] = [v]
                    tot_w += w
                    tot_v += v
        if not by or tot_w <= W:
            return tot_v
        return dispatch(None, W, tot_v, by=by)
    items = []
    append = items.append
    if all_usable:
        for w, v in zip(ws, vs):
            if v > 0:
                append((w, v))
        if tot_w is None:
            tot_w = sum(ws)
            tot_v = sum(vs)
    else:
        tot_w = 0
        tot_v = 0
        for w, v in zip(ws, vs):
            if w <= W and v > 0:
                append((w, v))
                tot_w += w
                tot_v += v
    if not items or tot_w <= W:
        return tot_v
    return dispatch(items, W, tot_v)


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
    append = out.append
    for _ in range(t):
        n = nums[i]
        W = nums[i + 1]
        i += 2
        if n == 0 or W == 0:
            i += 2 * n
            append("0")
            continue
        ws = nums[i:i + 2 * n:2]
        vs = nums[i + 1:i + 2 * n:2]
        i += 2 * n
        if max(ws) <= W:
            tot_w = sum(ws)
            if tot_w <= W:
                append(str(sum(vs)))
                continue
            append(str(solve_case(ws, vs, W, True, tot_w, sum(vs))))
        else:
            append(str(solve_case(ws, vs, W, False)))
    os.makedirs(dst, exist_ok=True)
    stem = name.rsplit(".", 1)[0]
    with open(os.path.join(dst, stem + ".out"), "wb") as fh:
        fh.write(("\n".join(out) + "\n").encode())


if __name__ == "__main__":
    main()
