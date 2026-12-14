import os
import sys

sys.setrecursionlimit(10000)


def solve_sparse(adj, n):
    """Exact minimum vertex cover by branch-and-reduce on bitmasks.

    Reductions: isolated vertices, leaves (take the neighbour),
    degree-2 triangles (take the two neighbours) and degree-2 folding
    (merge the two neighbours into one vertex, +1).  The remaining core
    has minimum degree >= 3 and is split into components; branching
    picks a maximum-degree vertex v: either v is in the cover, or all
    of its neighbours are.  A greedy matching gives a lower bound used
    to prune the second branch.  Memoised on the alive mask (and on the
    adjacency tuple once folding has changed the graph).
    """
    memo = {}

    def matching_lb(mask, ad):
        cnt = 0
        m = mask
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            nb = ad[v] & m
            if nb:
                u = (nb & -nb).bit_length() - 1
                m &= ~(lsb | (1 << u))
                cnt += 1
            else:
                m ^= lsb
        return cnt

    def rec(mask, ad):
        key = mask if ad is adj else (mask, ad)
        hit = memo.get(key)
        if hit is not None:
            return hit
        add = 0
        result = None
        while True:
            if not mask:
                result = add
                break
            # Degrees, isolated and leaf/degree-2 detection in one scan.
            iso = 0
            leaf_nb = -1
            deg2 = -1
            deg2_nb = 0
            max_v = -1
            max_d = -1
            m = mask
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                nb = ad[v] & mask
                d = nb.bit_count()
                if d == 0:
                    iso |= lsb
                elif d == 1:
                    if leaf_nb < 0:
                        leaf_nb = (nb & -nb).bit_length() - 1
                elif d == 2:
                    if deg2 < 0:
                        deg2 = v
                        deg2_nb = nb
                if d > max_d:
                    max_d = d
                    max_v = v
            if iso:
                mask &= ~iso
                continue
            if leaf_nb >= 0:
                # Some optimum contains the leaf's neighbour.
                add += 1
                mask &= ~(1 << leaf_nb)
                continue
            if deg2 >= 0:
                a = (deg2_nb & -deg2_nb).bit_length() - 1
                b = (deg2_nb ^ (1 << a)).bit_length() - 1
                if (ad[a] >> b) & 1:
                    # Triangle: some optimum contains both neighbours.
                    add += 2
                    mask &= ~((1 << a) | (1 << b))
                    continue
                # Folding: merge a and b into one vertex (slot a),
                # drop deg2 and b; tau(G) = 1 + tau(G').
                nbrs = ((ad[a] | ad[b]) & mask) & ~((1 << deg2) | (1 << a) | (1 << b))
                new = list(ad)
                drop = (1 << deg2) | (1 << a) | (1 << b)
                mm = nbrs
                while mm:
                    lsb = mm & -mm
                    x = lsb.bit_length() - 1
                    mm ^= lsb
                    new[x] = (new[x] & ~drop) | (1 << a)
                new[a] = nbrs
                new[deg2] = 0
                new[b] = 0
                result = add + 1 + rec(mask & ~((1 << deg2) | (1 << b)), tuple(new))
                break
            # Minimum degree >= 3: split off a component if disconnected.
            seed = mask & -mask
            comp = seed
            frontier = seed
            while frontier:
                nxt = 0
                mm = frontier
                while mm:
                    lsb = mm & -mm
                    mm ^= lsb
                    nxt |= ad[lsb.bit_length() - 1]
                frontier = nxt & mask & ~comp
                comp |= frontier
            if comp != mask:
                result = add + rec(comp, ad) + rec(mask & ~comp, ad)
                break
            # Branch on a maximum-degree vertex.
            v = max_v
            nb = ad[v] & mask
            rest = mask & ~((1 << v) | nb)
            # Branch 1: v in the cover.  Branch 2: all neighbours in.
            best = 1 + rec(mask & ~(1 << v), ad)
            if max_d + matching_lb(rest, ad) < best:
                cand = max_d + rec(rest, ad)
                if cand < best:
                    best = cand
            result = add + best
            break
        memo[key] = result
        return result

    return rec((1 << n) - 1, adj)


def solve_dense(adj, n):
    """Exact cover via maximum clique on the complement (Tomita MCQ).

    tau(G) = n - alpha(G), and alpha(G) is the clique number of the
    complement.  Greedy colouring of the candidate set (colour classes
    are cliques of G) bounds the clique still reachable.
    """
    full = (1 << n) - 1
    comp = [full & ~adj[v] & ~(1 << v) for v in range(n)]

    # Greedy independent sets (cliques in complement) for a first bound,
    # scanning a few cheap vertex orders and keeping the largest.
    order = sorted(range(n), key=lambda v: adj[v].bit_count())
    best = 0
    for seq in (order, order[::-1], range(n)):
        blocked = 0
        cnt = 0
        for v in seq:
            if not (blocked >> v) & 1:
                cnt += 1
                blocked |= (1 << v) | adj[v]
        if cnt > best:
            best = cnt

    def colour_sort(p):
        # Bitmask greedy colouring of the complement: each colour class
        # is a clique of G, so a complement clique takes at most one
        # vertex per class and the colour number bounds its size.
        out = []
        cols = []
        colour = 0
        while p:
            colour += 1
            avail = p
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                out.append(v)
                cols.append(colour)
                p ^= lsb
                avail &= ~comp[v]
                avail ^= lsb
        return out, cols

    def expand(cands, cols, mask, depth):
        nonlocal best
        for i in range(len(cands) - 1, -1, -1):
            if depth + cols[i] <= best:
                return
            v = cands[i]
            new = mask & comp[v]
            if new:
                nc, ncol = colour_sort(new)
                expand(nc, ncol, new, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            mask &= ~(1 << v)

    cands, cols = colour_sort(full)
    expand(cands, cols, full, 0)
    return n - best


def solve_one(adj, n):
    if n == 0:
        return 0
    edges2 = 0
    for v in range(n):
        edges2 += adj[v].bit_count()
    if edges2 == 0:
        return 0
    # Sparse cores reduce beautifully; denser graphs are easier through
    # the complement clique.  Average degree 3.5 is the crossover used.
    if 2 * edges2 <= 7 * n:
        return solve_sparse(tuple(adj), n)
    return solve_dense(adj, n)


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return []
    t = nums[0]
    pos = 1
    out = []
    total = len(nums)
    for _ in range(t):
        if pos + 1 >= total:
            break
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        end = pos + 2 * m
        if end > total:
            end = total
        while pos < end:
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if u != v and 0 <= u < n and 0 <= v < n:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        pos = end
        out.append(str(solve_one(adj, n)))
    return out


def main():
    in_name = None
    try:
        for name in os.listdir("/input"):
            if name.endswith(".in"):
                in_name = name
                break
    except OSError:
        in_name = None
    if in_name is not None:
        with open("/input/" + in_name, "rb") as fh:
            data = fh.read()
        answers = solve_batch(data)
        try:
            os.makedirs("/output", exist_ok=True)
        except OSError:
            pass
        with open("/output/" + in_name[:-3] + ".out", "w") as fh:
            fh.write("\n".join(answers))
            if answers:
                fh.write("\n")
        return
    data = sys.stdin.buffer.read()
    if data.strip():
        answers = solve_batch(data)
        sys.stdout.write("\n".join(answers))
        if answers:
            sys.stdout.write("\n")


if __name__ == "__main__":
    main()
