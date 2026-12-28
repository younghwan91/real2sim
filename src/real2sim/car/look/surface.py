"""A fine, smooth surface that hangs on the nodes of coarse elements.

    fine = refine(nodes, faces)       # once, from the thing at rest
    fine.hang @ later                 # (V, 3) its vertices when the nodes are at `later`

Every vertex is a fixed weighted sum of nodes, so the surface follows any motion of them, a turn exactly. It passes through the nodes.
Between two nodes it is a cubic whose slopes at both ends are those of the plane that fits the neighbours best; in the middle of a
quadrilateral the four cubics around it are blended (Coons). Neighbours count only as far as the sheet goes on smoothly: at an edge
that is sharp at rest, or where the sheet ends, the slope is that of the edge line itself, so both sides share it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

SHARP = np.radians(
    40
)  # two elements that meet at a larger angle are two surfaces; a rounded edge of the car has one or two elements
CORNER = np.radians(50)  # an edge line that turns by more than this at a node has a corner there


@dataclass
class Fine:
    faces: np.ndarray  # (T, 3) int32, rows of vertices, counter-clockwise seen from outside
    owner: np.ndarray  # (T,) int32, the coarse face each belongs to
    hang: sparse.csr_matrix  # (V, N) shares of the nodes in every vertex, each row with the sum 1


def refine(
    nodes: np.ndarray,
    faces: np.ndarray,
    *,
    sheet: np.ndarray | None = None,
    fine: np.ndarray | None = None,
    lost: np.ndarray | None = None,
    inside: np.ndarray | None = None,
) -> Fine:
    """`faces` (M, 4): a triangle repeats its last corner. `sheet` (M,): faces of different numbers never join smoothly. `fine` (M,)
    bool: which are cut in four; the others stay as they are. `lost` (M,) bool: they break away some day, so nothing else may hang on
    what only they hold. `inside`: a point from which all surfaces look away."""
    nodes, faces = np.asarray(nodes, float), np.asarray(faces, np.int64)
    everywhere = np.ones(len(faces), bool)
    fine = everywhere if fine is None else fine
    lost = ~everywhere if lost is None else lost
    sheet = np.zeros(len(faces), np.int64) if sheet is None else np.asarray(sheet, np.int64)
    net = _Net(nodes, faces, 2 * sheet + lost)
    faces, flipped = _one_way(net, faces, nodes, inside)
    if flipped.any():
        net = _Net(nodes, faces, 2 * sheet + lost)
    return _cut(net, fine, _slopes(net, np.unique(faces[lost])))


class _Net:
    """Corners, edges and the smooth neighbourhoods of a mesh. A corner is a face at one of its nodes; its number is also that of the
    edge from it to the next corner of the face."""

    def __init__(self, nodes: np.ndarray, faces: np.ndarray, sheet: np.ndarray) -> None:
        self.nodes, self.faces = nodes, faces
        self.count = np.where(faces[:, 2] == faces[:, 3], 3, 4)
        self.first = np.r_[0, np.cumsum(self.count)]
        self.face = np.repeat(np.arange(len(faces)), self.count)
        self.place = np.arange(len(self.face)) - self.first[self.face]
        self.node = faces[self.face, self.place]
        self.next = self.first[self.face] + (self.place + 1) % self.count[self.face]
        self.end = self.node[self.next]
        corners = nodes[faces]
        big = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
        flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        big = np.where(self.count[:, None] == 3, flat, big)
        self.area = np.linalg.norm(big, axis=1) / 2
        self.normal = big / np.maximum(2 * self.area[:, None], 1e-30)
        self._join(sheet)

    def _join(self, sheet: np.ndarray) -> None:
        """`pairs`: the edges (2, S) over which two faces of a sheet go on smoothly, and `same`: whether both are written the same way
        round. `line`: number of the undirected edge of every corner."""
        low, high = np.minimum(self.node, self.end), np.maximum(self.node, self.end)
        self.line = np.unique(low * len(self.nodes) + high, return_inverse=True)[1].reshape(-1)
        order = np.lexsort((sheet[self.face], self.line))
        key = np.stack([self.line[order], sheet[self.face][order]])
        starts = np.flatnonzero(np.r_[True, (key[:, 1:] != key[:, :-1]).any(0)])
        two = starts[np.diff(np.r_[starts, len(order)]) == 2]
        a, b = order[two], order[two + 1]
        self.same = self.node[a] != self.node[b]
        turn = np.einsum("ij,ij->i", self.normal[self.face[a]], self.normal[self.face[b]]) * np.where(self.same, 1, -1)
        smooth = turn > np.cos(SHARP)
        self.pairs, self.same = np.stack([a[smooth], b[smooth]]), self.same[smooth]


def _one_way(
    net: _Net, faces: np.ndarray, nodes: np.ndarray, inside: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """The faces with their corners in the same order as those of their smooth neighbours, seen from outside; and which were turned."""
    count = len(faces)
    a, b = net.face[net.pairs]
    crossed = np.where(net.same, 0, count)
    rows, columns = np.r_[a, a + count], np.r_[b + crossed, (b + count + crossed) % (2 * count)]
    label = connected_components(_links(rows, columns, 2 * count), directed=False)[1]
    flipped = label[:count] > label[count:]
    if inside is not None:
        piece = np.minimum(label[:count], label[count:])
        way = np.einsum("ij,ij->i", net.normal, nodes[faces].mean(1) - inside) * net.area * np.where(flipped, -1, 1)
        flipped ^= np.bincount(piece, way, 2 * count)[piece] < 0
    turned = faces.copy()
    four, three = flipped & (net.count == 4), flipped & (net.count == 3)
    turned[four] = faces[four][:, [0, 3, 2, 1]]
    turned[three] = faces[three][:, [0, 2, 1, 1]]
    return turned, flipped


def _links(rows: np.ndarray, columns: np.ndarray, size: int) -> sparse.coo_matrix:
    return sparse.coo_matrix((np.ones(len(rows), np.int8), (rows, columns)), (size, size))


def _slopes(net: _Net, loose: np.ndarray) -> sparse.csr_matrix:
    """(2 C, N) for every corner c: in row c the way that the surface would take from the corner's node along its edge if it went on as
    it starts there, in row C + c the same from the edge's other end back. `loose`: nodes at which the surface is taken to be flat along
    every edge."""
    corners, size = len(net.node), len(net.nodes)
    fan = _fans(net)
    smooth = np.zeros(corners, bool)
    smooth[net.pairs.ravel()] = True
    straight = np.isin(np.arange(size), loose)
    plane = _planes(net, fan)
    start, back = np.arange(corners), net.next
    ends = [(start, net.node, net.end), (back, net.end, net.node)]
    rows = []
    for corner, node, other in ends:
        inner = plane(fan[corner], node, other)
        rim = _along(net, smooth, node, other)
        kept = sparse.diags((smooth & ~straight[node]).astype(float)) @ inner
        kept += sparse.diags((~smooth & ~straight[node]).astype(float)) @ rim
        rows.append(kept + sparse.diags(straight[node].astype(float)) @ _step(node, other, size))
    return sparse.vstack(rows, "csr")


def _step(node: np.ndarray, other: np.ndarray, size: int) -> sparse.csr_matrix:
    """(len(node), N) other - node"""
    row = np.arange(len(node))
    ones = np.ones(len(node))
    return sparse.csr_matrix((np.r_[ones, -ones], (np.r_[row, row], np.r_[other, node])), (len(node), size))


def _fans(net: _Net) -> np.ndarray:
    """(C,) for every corner the number of the smooth piece of surface around its node to which it belongs."""
    a, b = net.pairs
    ahead, after = net.next[a], net.next[b]
    # Both faces have the two nodes of the edge: written the same way round, one starts where the other ends
    rows = np.r_[a, ahead]
    columns = np.r_[np.where(net.same, after, b), np.where(net.same, b, after)]
    return connected_components(_links(rows, columns, len(net.node)), directed=False)[1]


def _planes(net: _Net, fan: np.ndarray):
    """A function (fans, nodes, other ends) -> (Q, N): the way to each other end on the plane that fits the fan's nodes best."""
    size, fans = len(net.nodes), fan.max() + 1
    centre = np.zeros(fans, np.int64)
    centre[fan] = net.node
    normal = np.zeros((fans, 3))
    np.add.at(normal, fan, net.normal[net.face] * net.area[net.face, None])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    side = np.where(np.abs(normal[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]])
    right = np.cross(normal, side)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    up = np.cross(normal, right)

    def flat(which: np.ndarray, other: np.ndarray) -> np.ndarray:
        """(Q, 2) the way from the fan's node to another node, laid down on its plane at its full length."""
        way = net.nodes[other] - net.nodes[centre[which]]
        down = np.stack([np.einsum("ij,ij->i", way, axis[which]) for axis in (right, up)], 1)
        return down * (np.linalg.norm(way, axis=1) / np.maximum(np.linalg.norm(down, axis=1), 1e-30))[:, None]

    whole = net.faces[net.face]
    pair = np.unique(np.stack([np.repeat(fan, 4), whole.ravel()]), axis=1)
    pair = pair[:, pair[1] != centre[pair[0]]]
    place = flat(*pair)
    weight = 1 / np.maximum((place**2).sum(1), 1e-30)
    moment = np.stack(
        [np.bincount(pair[0], weight * place[:, i] * place[:, j], fans) for i, j in ((0, 0), (0, 1), (1, 1))], 1
    )
    moment[:, [0, 2]] += 1e-9 * moment[:, [0, 2]].sum(1, keepdims=True)
    size2 = moment[:, 0] * moment[:, 2] - moment[:, 1] ** 2
    inverse = np.stack([moment[:, 2], -moment[:, 1], moment[:, 0]], 1) / size2[:, None]
    grade = np.stack([inverse[pair[0], 0] * place[:, 0] + inverse[pair[0], 1] * place[:, 1],
                      inverse[pair[0], 1] * place[:, 0] + inverse[pair[0], 2] * place[:, 1]], 1) * weight[:, None]  # fmt: skip
    slope = [sparse.csr_matrix((grade[:, k], (pair[0], pair[1])), (fans, size)) for k in (0, 1)]
    here = sparse.csr_matrix((np.ones(fans), (np.arange(fans), centre)), (fans, size))
    slope = [s - sparse.diags(np.asarray(s.sum(1)).ravel()) @ here for s in slope]

    def to(which: np.ndarray, node: np.ndarray, other: np.ndarray) -> sparse.csr_matrix:
        way = flat(which, other)
        return sparse.diags(way[:, 0]) @ slope[0][which] + sparse.diags(way[:, 1]) @ slope[1][which]

    return to


def _along(net: _Net, smooth: np.ndarray, node: np.ndarray, other: np.ndarray) -> sparse.csr_matrix:
    """(C, N) the way from `node` to `other` along the line of sharp edges through both, as a parabola through the node and its two
    neighbours on that line starts; straight where the line ends, forks or has a corner."""
    size = len(net.nodes)
    first = np.unique(net.line[~smooth], return_index=True)[1]
    rim = np.flatnonzero(~smooth)[first]
    ends = np.concatenate([np.stack([net.node[rim], net.end[rim]], 1), np.stack([net.end[rim], net.node[rim]], 1)])
    ends = ends[np.argsort(ends[:, 0], kind="stable")]
    many = np.bincount(ends[:, 0], minlength=size)
    begin = np.r_[0, np.cumsum(many)[:-1]]
    two = many[node] == 2
    one, another = (ends[np.minimum(begin[node] + k, len(ends) - 1), 1] for k in (0, 1))
    before = np.where(one == other, another, one)
    known = two & ((one == other) | (another == other))
    before = np.where(known, before, node)
    ahead, behind = net.nodes[other] - net.nodes[node], net.nodes[node] - net.nodes[before]
    long, short = np.linalg.norm(ahead, axis=1), np.linalg.norm(behind, axis=1)
    bend = np.einsum("ij,ij->i", ahead, behind) / np.maximum(long * short, 1e-30)
    known &= bend > np.cos(CORNER)
    share = np.where(known, short / np.maximum(long + short, 1e-30), 1.0)  # of the step ahead; the rest is that behind
    back = np.where(known, (1 - share) * long / np.maximum(short, 1e-30), 0.0)
    return sparse.diags(share) @ _step(node, other, size) + sparse.diags(back) @ _step(before, node, size)


def _cut(net: _Net, fine: np.ndarray, slopes: sparse.csr_matrix) -> Fine:
    """Vertices at the nodes, one for each fan; in the middle of the edges, one for a smooth edge and two for a sharp one; and in the
    middle of the quadrilaterals."""
    corners, size = len(net.node), len(net.nodes)
    fan = _fans(net)
    fans = fan.max() + 1
    at_node = np.zeros(fans, np.int64)
    at_node[fan] = net.node
    unit = sparse.identity(size, format="csr")
    middle = (unit[net.node] + unit[net.end]) / 2 + (slopes[:corners] + slopes[corners:]) / 8

    shared = np.arange(corners)
    shared[net.pairs[1]] = net.pairs[0]
    split = fine[net.face]
    used = np.unique(shared[split])
    place = np.full(corners, -1)
    place[used] = fans + np.arange(len(used))
    mid = place[shared]

    four = np.flatnonzero(fine & (net.count == 4))
    begin = net.first[four]
    edge = begin[:, None] + np.arange(4)
    centre = sum(middle[edge[:, k]] for k in range(4)) / 2 - sum(unit[net.node[edge[:, k]]] for k in range(4)) / 4
    heart = fans + len(used) + np.arange(len(four))
    hang = sparse.vstack([unit[at_node], middle[used], centre], "csr")

    faces, owner = [], []

    def add(rows: np.ndarray, *abc: np.ndarray) -> None:
        faces.append(np.stack(abc, 1))
        owner.append(rows)

    for k in range(4):  # around the middle of a quadrilateral
        here, before = edge[:, k], edge[:, k - 1]
        add(four, fan[here], mid[here], heart)
        add(four, fan[here], heart, mid[before])
    three = np.flatnonzero(fine & (net.count == 3))
    edge = net.first[three][:, None] + np.arange(3)
    for k in range(3):
        add(three, fan[edge[:, k]], mid[edge[:, k]], mid[edge[:, k - 1]])
    add(three, *(mid[edge[:, k]] for k in range(3)))
    whole = np.flatnonzero(~fine)
    edge = net.first[whole][:, None] + np.arange(3)
    add(whole, *(fan[edge[:, k]] for k in range(3)))
    whole = whole[net.count[whole] == 4]
    begin = net.first[whole]
    add(whole, fan[begin], fan[begin + 2], fan[begin + 3])
    owner = np.concatenate(owner)
    order = np.argsort(owner, kind="stable")
    hang.eliminate_zeros()
    return Fine(np.concatenate(faces)[order].astype(np.int32), owner[order].astype(np.int32), hang)
