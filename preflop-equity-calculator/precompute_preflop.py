"""
Precompute heads-up pre-flop equity (vs. random opponent hand) for all 169
canonical Texas Hold'em hole hands via exhaustive enumeration.

Output: preflop_equity.json
"""
import json
import os
import time
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import eval7
import numpy as np

# Card encoding: int 0..51 = rank * 4 + suit (used for canonical-rep bookkeeping
# and for indexing into ALL_CARDS, which holds the eval7.Card object for each id).
# rank: 0=2, 1=3, ..., 8=T, 9=J, 10=Q, 11=K, 12=A
# suit: 0=c, 1=d, 2=h, 3=s
RANKS = "23456789TJQKA"
SUITS = "cdhs"
CARD_STR = [r + s for r in RANKS for s in SUITS]
ALL_CARDS = [eval7.Card(s) for s in CARD_STR]
_evaluate = eval7.evaluate

N_DECK = 52
N_BOARD = 5
N_REMAINING = N_DECK - N_BOARD  # 47
N_HOLES = N_REMAINING * (N_REMAINING - 1) // 2  # C(47, 2) = 1081
N_BOARDS = 2_598_960  # C(52, 5)
TOTAL_PER_HAND = 2_097_572_400  # C(50, 5) * C(45, 2)


def build_canonical_reps():
    """169 reps: (canonical_name, (card_int_1, card_int_2)).

    Pocket pairs use suits c+d. Suited use suit c. Offsuit uses c+d.
    The choice doesn't affect equity (suit symmetry); we just need a valid rep.
    """
    reps = []
    # Pocket pairs (13)
    for r in range(13):
        name = RANKS[r] + RANKS[r]
        reps.append((name, (r * 4 + 0, r * 4 + 1)))
    # Non-pairs (78 + 78). Higher rank first in name.
    for r1 in range(13):
        for r2 in range(r1):
            high = RANKS[r1]
            low = RANKS[r2]
            reps.append((high + low + "s", (r1 * 4 + 0, r2 * 4 + 0)))
            reps.append((high + low + "o", (r1 * 4 + 0, r2 * 4 + 1)))
    return reps


REPS = build_canonical_reps()
assert len(REPS) == 169


# For each hole h (0..1080) in the C(47, 2) ordering, precompute the 990
# hole indices that are disjoint from h (don't share either of h's two
# local card indices). Shape: (1081, 990) int32. ~4 MB. This structure
# depends only on the combinatorial C(47, 2) ordering, not on the specific
# remaining cards, so it's the same for every board.
def build_disjoint_holes():
    holes = []  # list of (i, j) with i < j
    hole_index = {}
    h = 0
    for i in range(N_REMAINING):
        for j in range(i + 1, N_REMAINING):
            holes.append((i, j))
            hole_index[(i, j)] = h
            h += 1
    out = np.empty((N_HOLES, N_HOLES - 91), dtype=np.int32)  # 990 disjoint per hole
    for h, (i, j) in enumerate(holes):
        disjoint = []
        for k, (ii, jj) in enumerate(holes):
            if ii != i and ii != j and jj != i and jj != j:
                disjoint.append(k)
        out[h] = disjoint
    return out, hole_index


DISJOINT_HOLES, HOLE_INDEX = build_disjoint_holes()
assert DISJOINT_HOLES.shape == (1081, 990)


def process_board(board, remaining, card_to_local, scores_buf, acc, names_arr,
                  rep_hole_idx_buf, cards_buf, remaining_cards):
    """Process one 5-card board: evaluate the 1,081 holes, then for each
    valid canonical rep, count W/T/L vs the 990 disjoint opponent holes.

    cards_buf is a 7-element list with positions 2..6 already populated with
    the board's eval7.Card objects; we mutate slots 0..1 for each hole and
    pass the same list to _evaluate.
    """
    h = 0
    for i in range(N_REMAINING):
        cards_buf[0] = remaining_cards[i]
        for j in range(i + 1, N_REMAINING):
            cards_buf[1] = remaining_cards[j]
            scores_buf[h] = _evaluate(cards_buf)
            h += 1

    # Build the array of valid reps' hole indices for this board, plus the
    # parallel list of canonical names to credit.
    board_set = set(board)
    n_valid = 0
    valid_names = []
    for name, (rep_c1, rep_c2) in REPS:
        if rep_c1 in board_set or rep_c2 in board_set:
            continue
        i = card_to_local[rep_c1]
        j = card_to_local[rep_c2]
        if i > j:
            i, j = j, i
        rep_hole_idx_buf[n_valid] = HOLE_INDEX[(i, j)]
        valid_names.append(name)
        n_valid += 1

    if n_valid == 0:
        return

    rep_indices = rep_hole_idx_buf[:n_valid]                 # (n_valid,)
    rep_scores = scores_buf[rep_indices]                     # (n_valid,)
    opp_index_matrix = DISJOINT_HOLES[rep_indices]           # (n_valid, 990)
    opp_score_matrix = scores_buf[opp_index_matrix]          # (n_valid, 990)

    # eval7: higher value = stronger hand.
    rep_col = rep_scores[:, None]
    wins_arr = (rep_col > opp_score_matrix).sum(axis=1)
    losses_arr = (rep_col < opp_score_matrix).sum(axis=1)
    ties_arr = (rep_col == opp_score_matrix).sum(axis=1)

    for k, name in enumerate(valid_names):
        bucket = acc[name]
        bucket["wins"] += int(wins_arr[k])
        bucket["losses"] += int(losses_arr[k])
        bucket["ties"] += int(ties_arr[k])


def run_worker(worker_id, n_workers, max_boards):
    """Process every n_workers-th board (board_idx % n_workers == worker_id).
    Returns local accumulator dict.

    If max_boards is set, each worker processes max_boards // n_workers boards
    (so total processed across all workers ≈ max_boards). Useful for benchmarking.
    """
    acc = {name: {"wins": 0, "ties": 0, "losses": 0} for name, _ in REPS}
    scores_buf = np.empty(N_HOLES, dtype=np.int32)
    rep_hole_idx_buf = np.empty(169, dtype=np.int32)
    names_arr = [name for name, _ in REPS]
    cards_buf = [None] * 7

    per_worker_limit = (max_boards // n_workers) if max_boards is not None else None
    n_processed = 0
    report_interval = 5_000 if (max_boards and max_boards <= 50_000) else 50_000
    start = time.time()
    last_report = start

    for board_idx, board in enumerate(combinations(range(N_DECK), N_BOARD)):
        if board_idx % n_workers != worker_id:
            continue
        if per_worker_limit is not None and n_processed >= per_worker_limit:
            break

        board_set = set(board)
        remaining = [c for c in range(N_DECK) if c not in board_set]
        card_to_local = {c: idx for idx, c in enumerate(remaining)}
        remaining_cards = [ALL_CARDS[c] for c in remaining]
        for k, c in enumerate(board):
            cards_buf[k + 2] = ALL_CARDS[c]

        process_board(board, remaining, card_to_local, scores_buf, acc,
                      names_arr, rep_hole_idx_buf, cards_buf, remaining_cards)
        n_processed += 1

        # Worker 0 prints progress on behalf of the pool.
        if worker_id == 0 and n_processed % report_interval == 0:
            now = time.time()
            elapsed = now - start
            per_worker_total = (
                per_worker_limit
                if per_worker_limit is not None
                else N_BOARDS // n_workers
            )
            progress = n_processed / per_worker_total
            eta = elapsed / progress - elapsed if progress > 0 else 0
            interval = now - last_report
            rate = report_interval / interval if interval > 0 else 0
            print(
                f"  worker0 {n_processed:>8,}/{per_worker_total:,} "
                f"({progress*100:5.1f}%) | "
                f"{rate:6.0f} boards/s | "
                f"elapsed {elapsed/60:6.1f}m | "
                f"ETA {eta/60:6.1f}m",
                flush=True,
            )
            last_report = now

    return acc, n_processed


def merge_accumulators(results):
    final = {name: {"wins": 0, "ties": 0, "losses": 0} for name, _ in REPS}
    total_processed = 0
    for acc, n_processed in results:
        total_processed += n_processed
        for name, counts in acc.items():
            bucket = final[name]
            bucket["wins"] += counts["wins"]
            bucket["losses"] += counts["losses"]
            bucket["ties"] += counts["ties"]
    return final, total_processed


def main(max_boards=None, n_workers=None):
    n_workers = n_workers or os.cpu_count()
    print(f"Running with {n_workers} worker(s)"
          + (f", benchmark mode: ~{max_boards:,} boards total" if max_boards else ""))
    start = time.time()

    if n_workers == 1:
        results = [run_worker(0, 1, max_boards)]
    else:
        with Pool(n_workers) as pool:
            results = pool.starmap(
                run_worker,
                [(i, n_workers, max_boards) for i in range(n_workers)],
            )

    final_acc, total_processed = merge_accumulators(results)
    elapsed = time.time() - start
    print(f"\nProcessed {total_processed:,} boards in {elapsed/60:.2f} min "
          f"({total_processed/elapsed:.0f} boards/s aggregate)")

    output = {
        "total_combos_per_hand": TOTAL_PER_HAND,
        "hands": final_acc,
    }
    out_path = Path(__file__).parent / "preflop_equity.json"
    with out_path.open("w") as f:
        json.dump(output, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    import sys

    max_boards = int(sys.argv[1]) if len(sys.argv) > 1 else None
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    main(max_boards=max_boards, n_workers=n_workers)
