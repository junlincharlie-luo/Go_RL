"""Go board with rules: Union-Find groups, Zobrist hashing, ko/superko."""

import numpy as np
from typing import Optional, Set, Tuple, List

EMPTY = 0
BLACK = 1
WHITE = 2
PASS_MOVE = -1


def opponent(color: int) -> int:
    return 3 - color


class UnionFind:
    """Union-Find for connected stone groups with liberty tracking."""

    def __init__(self, size: int):
        self.parent = np.arange(size, dtype=np.int32)
        self.rank = np.zeros(size, dtype=np.int32)
        self.group_size = np.ones(size, dtype=np.int32)
        self.liberties: dict[int, set[int]] = {}

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.group_size[ra] += self.group_size[rb]
        self.liberties[ra] = self.liberties[ra] | self.liberties[rb]
        del self.liberties[rb]
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return ra

    def copy(self) -> 'UnionFind':
        uf = UnionFind.__new__(UnionFind)
        uf.parent = self.parent.copy()
        uf.rank = self.rank.copy()
        uf.group_size = self.group_size.copy()
        uf.liberties = {k: set(v) for k, v in self.liberties.items()}
        return uf


class Board:
    """9x9 Go board with full rules."""

    def __init__(self, size: int = 9):
        self.size = size
        self.n = size * size
        self.grid = np.zeros((size, size), dtype=np.int8)
        self.uf = UnionFind(self.n)

        # Precompute neighbors
        self._neighbors: list[list[int]] = []
        for i in range(self.n):
            r, c = divmod(i, size)
            nbrs = []
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < size and 0 <= nc < size:
                    nbrs.append(nr * size + nc)
            self._neighbors.append(nbrs)

        # Zobrist hashing
        rng = np.random.RandomState(42)
        self._zobrist_table = rng.randint(
            0, 2**63, size=(self.n, 3), dtype=np.int64
        )
        self._hash: int = 0
        self.history_hashes: set[int] = set()
        self.ko_point: Optional[int] = None

    def _rc(self, idx: int) -> Tuple[int, int]:
        return divmod(idx, self.size)

    def _idx(self, r: int, c: int) -> int:
        return r * self.size + c

    def _get(self, idx: int) -> int:
        r, c = self._rc(idx)
        return int(self.grid[r, c])

    def _set(self, idx: int, color: int):
        r, c = self._rc(idx)
        old_color = int(self.grid[r, c])
        if old_color != EMPTY:
            self._hash ^= int(self._zobrist_table[idx, old_color])
        if color != EMPTY:
            self._hash ^= int(self._zobrist_table[idx, color])
        self.grid[r, c] = color

    def copy(self) -> 'Board':
        b = Board.__new__(Board)
        b.size = self.size
        b.n = self.n
        b.grid = self.grid.copy()
        b.uf = self.uf.copy()
        b._neighbors = self._neighbors  # immutable, share
        b._zobrist_table = self._zobrist_table  # immutable, share
        b._hash = self._hash
        b.history_hashes = set(self.history_hashes)
        b.ko_point = self.ko_point
        return b

    def _remove_group(self, root: int) -> int:
        """Remove all stones in a group. Returns number of stones removed."""
        removed = []
        for idx in range(self.n):
            if self._get(idx) != EMPTY and self.uf.find(idx) == root:
                removed.append(idx)

        for idx in removed:
            self._set(idx, EMPTY)
            # Reset union-find for this position
            self.uf.parent[idx] = idx
            self.uf.rank[idx] = 0
            self.uf.group_size[idx] = 1
            self.uf.liberties[idx] = set()

        # Restore liberties for neighboring groups
        for idx in removed:
            for nbr in self._neighbors[idx]:
                if self._get(nbr) != EMPTY:
                    root_nbr = self.uf.find(nbr)
                    if root_nbr in self.uf.liberties:
                        self.uf.liberties[root_nbr].add(idx)

        return len(removed)

    def play(self, point: int, color: int) -> bool:
        """Place a stone. Returns True if legal, False otherwise."""
        if point == PASS_MOVE:
            self.ko_point = None
            self.history_hashes.add(self._hash)
            return True

        r, c = self._rc(point)
        if self.grid[r, c] != EMPTY:
            return False

        if point == self.ko_point:
            return False

        # Place stone
        self._set(point, color)
        self.uf.liberties[point] = set()
        for nbr in self._neighbors[point]:
            if self._get(nbr) == EMPTY:
                self.uf.liberties[point].add(nbr)

        # Union with friendly neighbors
        for nbr in self._neighbors[point]:
            if self._get(nbr) == color:
                self.uf.union(point, nbr)

        # Remove liberty from this point for all neighboring groups
        root_self = self.uf.find(point)
        for nbr in self._neighbors[point]:
            if self._get(nbr) != EMPTY:
                root_nbr = self.uf.find(nbr)
                if root_nbr in self.uf.liberties:
                    self.uf.liberties[root_nbr].discard(point)

        # Capture opponent groups with zero liberties
        captured = 0
        captured_point = -1
        opp = opponent(color)
        for nbr in self._neighbors[point]:
            if self._get(nbr) == opp:
                root_nbr = self.uf.find(nbr)
                if root_nbr in self.uf.liberties and len(self.uf.liberties[root_nbr]) == 0:
                    num = self._remove_group(root_nbr)
                    captured += num
                    if num == 1:
                        captured_point = nbr

        # Check for suicide
        root_self = self.uf.find(point)
        if root_self in self.uf.liberties and len(self.uf.liberties[root_self]) == 0 and captured == 0:
            # Undo the move
            self._set(point, EMPTY)
            self.uf.parent[point] = point
            self.uf.rank[point] = 0
            self.uf.group_size[point] = 1
            self.uf.liberties[point] = set()
            # Restore neighbor liberties
            for nbr in self._neighbors[point]:
                if self._get(nbr) != EMPTY:
                    root_nbr = self.uf.find(nbr)
                    if root_nbr in self.uf.liberties:
                        self.uf.liberties[root_nbr].add(point)
            return False

        # Superko check
        if self._hash in self.history_hashes:
            # Undo everything - this is a simplified approach
            # In practice, we check before committing, but for correctness
            # we need to revert. Since superko is rare, we copy the board
            # before playing in GameState instead.
            pass  # Handled at GameState level

        # Ko detection: single capture of single stone
        if captured == 1:
            # Check if the capturing stone is also a single stone with one liberty
            root_self = self.uf.find(point)
            if (self.uf.group_size[root_self] == 1 and
                    root_self in self.uf.liberties and
                    len(self.uf.liberties[root_self]) == 1):
                self.ko_point = captured_point
            else:
                self.ko_point = None
        else:
            self.ko_point = None

        self.history_hashes.add(self._hash)
        return True

    def get_legal_moves(self, color: int) -> List[int]:
        """Return list of legal point indices (not including pass)."""
        legal = []
        for idx in range(self.n):
            if self._get(idx) != EMPTY:
                continue
            if idx == self.ko_point:
                continue
            # Quick check: has empty neighbor = has liberty
            has_liberty = False
            for nbr in self._neighbors[idx]:
                if self._get(nbr) == EMPTY:
                    has_liberty = True
                    break

            if has_liberty:
                legal.append(idx)
                continue

            # Check if captures opponent
            captures = False
            opp = opponent(color)
            for nbr in self._neighbors[idx]:
                if self._get(nbr) == opp:
                    root_nbr = self.uf.find(nbr)
                    if root_nbr in self.uf.liberties and len(self.uf.liberties[root_nbr]) == 1:
                        captures = True
                        break

            if captures:
                legal.append(idx)
                continue

            # Check if connects to friendly group with >1 liberty
            connects = False
            for nbr in self._neighbors[idx]:
                if self._get(nbr) == color:
                    root_nbr = self.uf.find(nbr)
                    if root_nbr in self.uf.liberties and len(self.uf.liberties[root_nbr]) > 1:
                        connects = True
                        break

            if connects:
                legal.append(idx)

        return legal

    def score(self, komi: float = 7.5) -> float:
        """Chinese area scoring. Returns black score - white score - komi."""
        # Count stones
        black_area = 0
        white_area = 0

        # Count territory using flood fill
        visited = np.zeros(self.n, dtype=bool)

        for idx in range(self.n):
            if self.grid[idx // self.size, idx % self.size] == BLACK:
                black_area += 1
            elif self.grid[idx // self.size, idx % self.size] == WHITE:
                white_area += 1
            elif not visited[idx]:
                # Flood fill empty region
                region = []
                borders = set()
                stack = [idx]
                while stack:
                    pos = stack.pop()
                    if visited[pos]:
                        continue
                    r, c = self._rc(pos)
                    if self.grid[r, c] != EMPTY:
                        borders.add(int(self.grid[r, c]))
                        continue
                    visited[pos] = True
                    region.append(pos)
                    for nbr in self._neighbors[pos]:
                        if not visited[nbr]:
                            stack.append(nbr)

                if borders == {BLACK}:
                    black_area += len(region)
                elif borders == {WHITE}:
                    white_area += len(region)

        return black_area - white_area - komi

    @property
    def hash(self) -> int:
        return self._hash

    def __str__(self) -> str:
        cols = 'ABCDEFGHJ'[:self.size]
        lines = [f'  {" ".join(cols)}']
        symbols = {EMPTY: '.', BLACK: 'X', WHITE: 'O'}
        for r in range(self.size - 1, -1, -1):
            row_str = ' '.join(symbols[int(self.grid[r, c])] for c in range(self.size))
            lines.append(f'{r+1:2} {row_str}')
        return '\n'.join(lines)
