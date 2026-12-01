import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Literal, Iterable, Iterator, Callable, Union, Sequence, Set
from collections import defaultdict
from numpy.typing import NDArray
from matplotlib.colors import Colormap
import itertools
import gudhi as gd
import math
import time
import seaborn as sns
from bisect import bisect_right
import warnings
import operator
from ._validation import validate_point_cloud

# ------- helper function -----------

def key(simplex):
    """
    Return a canonical, orientation-free key for a simplex.

    Parameters
    ----------
    simplex : iterable[int]
        Vertex ids of the simplex.

    Returns
    -------
    tuple
        Sorted tuple of vertex ids, suitable for hashing regardless of
        orientation.
    """
    return tuple(sorted(simplex))

def sign_of_determinant(vectors: Sequence[Sequence[float]] | NDArray) -> int:
    """
    Computes the sign of the determinant of d vectors in R^d.

    Parameters
    ----------
    vectors : array-like, shape (d, d)
        Collection of d vectors of length d.

    Returns
    -------
    int
        +1 if det > 0, -1 if det < 0.

    Raises
    ------
    ValueError
        If the matrix is invalid, degenerate, or numerically near-degenerate.

    Notes
    -----
    Divide by the largest absolute entry before computing the determinant.
    Reject normalized determinant magnitudes <= 1e-12. This conservative
    numerical cutoff is invariant under uniform scaling; it is not an exact
    degeneracy predicate. No higher-precision fallback is attempted.
    """
    A = np.array(vectors, dtype=float)
    if A.ndim != 2 or A.shape[0] == 0 or A.shape[0] != A.shape[1]:
        raise ValueError("Orientation requires a non-empty square matrix")
    scale = np.max(np.abs(A))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Orientation requires finite, nonzero edge vectors")
    determinant = np.linalg.det(A / scale)
    if not np.isfinite(determinant) or abs(determinant) <= 1e-12:
        raise ValueError("Degenerate or numerically near-degenerate edge matrix")
    return 1 if determinant > 0 else -1

def are_dict_keys_sorted(d):
    """
    Return True if dict keys are in ascending order (linear time).

    Parameters
    ----------
    d : dict
        Dictionary whose key insertion order is inspected.

    Returns
    -------
    bool
        True if keys appear in ascending order, False otherwise.
    """
    it = iter(d)  # iterates over keys in insertion order
    try:
        prev = next(it)
    except StopIteration:
        return True  # empty dict is trivially sorted

    for k in it:
        if k < prev:
            return False
        prev = k
    return True

def union_optional_sets(set1: Optional[Set], set2: Optional[Set]) -> Optional[Set]:
    """
    Return the union of two sets, where either set may be None.

    Parameters
    ----------
    set1 : set or None
        First set to union.
    set2 : set or None
        Second set to union.

    Returns
    -------
    set or None
        Union of the two sets, or None if both inputs are None.
    """
    if set1 is None and set2 is None:
        return None
    elif set1 is None:
        return set2
    elif set2 is None:
        return set1
    else:
        return set1 | set2

def simplex_orientation(simplex: Sequence[int], point_cloud: NDArray) -> int:
    """
    Compute the orientation of a simplex with respect to the ambient point cloud.

    Parameters
    ----------
    simplex : sequence[int]
        Vertex ids of the simplex.
    point_cloud : ndarray
        Coordinates of all vertices.

    Returns
    -------
    int
        +1 for positive orientation, -1 for negative orientation.

    Raises
    ------
    ValueError
        If the simplex is degenerate or its orientation fails the numerical
        check in ``sign_of_determinant``. The error identifies its vertex ids.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        vectors = [point_cloud[i]-point_cloud[simplex[0]] for i in simplex[1:]]
    try:
        return sign_of_determinant(vectors=vectors)
    except ValueError as error:
        raise ValueError(
            f"Cannot determine orientation reliably for simplex {tuple(simplex)}: "
            "degenerate, numerically near-degenerate, or non-finite edge vectors."
        ) from error


def _alpha_simplex_orientation(simplex: Sequence[int], point_cloud: NDArray) -> int:
    """Orientation of a top simplex of a Gudhi alpha complex.

    Gudhi builds the Delaunay triangulation with exact predicates, but can
    return flat or nearly flat slivers on the convex hull, for example for
    collinear sample points. Their filtration values are huge, far beyond
    typical scales. A nearly flat simplex gets the exact sign of its
    determinant (computed from the float coordinates with rational
    arithmetic); an exactly flat simplex gets orientation 0, so it adds no
    oriented boundary.
    """
    try:
        return simplex_orientation(simplex=simplex, point_cloud=point_cloud)
    except ValueError:
        pass
    from fractions import Fraction

    base = point_cloud[simplex[0]]
    M = [[Fraction(float(x)) - Fraction(float(b)) for x, b in zip(point_cloud[i], base)]
         for i in simplex[1:]]
    n = len(M)
    sign = 1
    for i in range(n):
        pivot = next((r for r in range(i, n) if M[r][i] != 0), None)
        if pivot is None:
            return 0
        if pivot != i:
            M[i], M[pivot] = M[pivot], M[i]
            sign = -sign
        if M[i][i] < 0:
            sign = -sign
        for r in range(i + 1, n):
            factor = M[r][i] / M[i][i]
            if factor:
                for c in range(i, n):
                    M[r][c] -= factor * M[i][c]
    return sign


def _validate_filtration(
    filtration: Iterable[tuple[Sequence[int], float]],
    n_points: int,
) -> list[tuple[tuple[int, ...], float]]:
    """Validate filtration and retain its simplex and tie order.

    A face must already have appeared when its coface is encountered. Checking
    immediate faces therefore verifies closure and inclusion order in one pass.

    Parameters
    ----------
    filtration : iterable of (sequence of int, float)
        Simplex-filtration pairs in ascending filtration order.
    n_points : int
        Number of available point-cloud vertices.

    Returns
    -------
    list of (tuple of int, float)
        Validated entries in their original order.

    Raises
    ------
    ValueError
        If an entry is degenerate, duplicated, out of order, or lacks an
        earlier face, or if its value or vertex index is invalid.
    """
    entries = []
    seen = set()
    previous_value = -math.inf

    for simplex, value in filtration:
        try:
            vertices = tuple(operator.index(vertex) for vertex in simplex)
        except TypeError as exc:
            raise ValueError("Filtration vertices must be integer indices") from exc
        if not vertices or len(set(vertices)) != len(vertices):
            raise ValueError(f"Filtration simplex {vertices} is empty or has repeated vertices")
        if any(vertex < 0 or vertex >= n_points for vertex in vertices):
            raise ValueError(f"Filtration simplex {vertices} has an invalid vertex index")

        try:
            filtration_value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid filtration value for simplex {vertices}") from exc
        if not math.isfinite(filtration_value):
            raise ValueError(f"Filtration value for simplex {vertices} must be finite")
        if filtration_value < previous_value:
            raise ValueError("Filtration values must be nondecreasing")

        simplex_key = tuple(sorted(vertices))
        if simplex_key in seen:
            raise ValueError(f"Filtration simplex {vertices} appears more than once")
        for face in itertools.combinations(simplex_key, len(simplex_key) - 1):
            if face and face not in seen:
                raise ValueError(f"Face {face} must precede filtration simplex {vertices}")

        entries.append((vertices, filtration_value))
        seen.add(simplex_key)
        previous_value = filtration_value

    return entries

def signed_boundary(simplex, orientation: int): 
    """
    Compute the oriented boundary of a simplex.

    Parameters
    ----------
    simplex : list[int]
        Vertices of the simplex whose boundary is computed.
    orientation : int
        Orientation (+1 or -1) of the simplex.

    Returns
    -------
    set[tuple]
        Set of oriented faces stored as (simplex_tuple, orientation).
    """
    return {(tuple(simplex[:i] + simplex[i+1:]), orientation* (-1)**i) for i in range(len(simplex))}

def boundary_faces_from_tetrahedra(
    tetrahedra: Iterable[Sequence[int]],
    point_cloud: NDArray,
) -> List[Tuple[int, int, int]]:
    """
    Compute boundary triangular faces of a tetrahedral complex.

    Tetrahedra are oriented using ``point_cloud``. Their signed boundaries are
    summed, and faces with net zero coefficient are removed. This cancels
    interior faces while preserving boundary faces.

    Parameters
    ----------
    tetrahedra : iterable[sequence[int]]
        Tetrahedra represented by vertex indices.
    point_cloud : ndarray
        Ambient coordinates for simplex vertices.

    Returns
    -------
    list[tuple[int, int, int]]
        Boundary triangular faces with canonical vertex order.

    Raises
    ------
    ValueError
        If a tetrahedron is degenerate or numerically near-degenerate.
    """
    face_coeffs: Dict[Tuple[int, int, int], int] = defaultdict(int)

    for tet in tetrahedra:
        tet_tuple = tuple(tet)
        orientation = simplex_orientation(simplex=tet_tuple, point_cloud=point_cloud)
        for face, face_orientation in signed_boundary(
            simplex=list(tet_tuple),
            orientation=orientation,
        ):
            face_coeffs[key(face)] += int(face_orientation)

    return [face for face, coeff in face_coeffs.items() if coeff != 0]

def merge_at_simplex(cycle1: "SignedChain", cycle2: "SignedChain", simplex: list[int]) -> "SignedChain":
    """
    Union two chains and remove the specified simplex if it
    appears with opposite orientation in the two chains.

    Parameters
    ----------
    cycle1 : SignedChain
        Chain to merge.
    cycle2 : SignedChain
        Chain to merge.
    simplex : list[int]
        Simplex that is being collapsed when the chains merge.

    Returns
    -------
    SignedChain
        New chain representing the merged cycles.
    """
    union = cycle1.signed_simplices | cycle2.signed_simplices
    return SignedChain(signed_simplices= union.difference({(tuple(simplex),1),(tuple(simplex),-1)}) )

def update_chain_with_diff(signed_simplices: Set[tuple], interior_diff: Set[tuple] | None, codim1_simplex_diff: Set[tuple] | None):
    """
    Apply stored simplex differences to a mutable set of signed simplices.

    Parameters
    ----------
    signed_simplices : set[tuple]
        Current oriented codimension-one simplices, stored as
        ``(simplex_tuple, orientation)``.
    interior_diff : set[tuple] | None
        Oriented full-dimensional simplices whose signed boundaries should be
        added to ``signed_simplices``.
    codim1_simplex_diff : set[tuple] | None
        Oriented codimension-one simplices to remove from ``signed_simplices``.

    Returns
    -------
    set[tuple]
        The same set object after applying the additions and removals.
    """

    if interior_diff is not None:
        for oriented_simplex in interior_diff:
            signed_simplices.update(signed_boundary(simplex =oriented_simplex[0], orientation=oriented_simplex[1]))

    if codim1_simplex_diff is not None:
        for oriented_simplex in codim1_simplex_diff:
            signed_simplices.remove(oriented_simplex)
    
    return signed_simplices

# ------------ Classes ---------------

@dataclass(slots=True)
class SignedChain: 
    """
    Oriented simplicial chain used as a cycle representative.

    Attributes
    ----------
    signed_simplices : set[tuple]
        Oriented codimension-one simplices, stored as
        ``(simplex_tuple, orientation)``.
    active_start, active_end : float
        Half-open filtration interval ``[active_start, active_end)`` on which
        this representative is active.
    interior_available : bool
        True when ``interior`` has been computed.
    interior : set[tuple] | None
        Oriented full-dimensional simplices whose boundary gives the chain's
        tracked interior.
    """
    signed_simplices: Set[tuple]        # oriented codimension-one simplices, stored as (simplex, orientation)
    active_start: float = float("-inf")
    active_end: float   = float("-inf")
    interior_available: bool = False
    interior: Set[tuple] | None = None        # oriented (d+1)-simplices, stored as (simplex, orientation)
    
    def cancel_simplex(self, simplex: list[int]) -> "SignedChain":
        """
        Remove a simplex that appears with both orientations in this chain.

        Parameters
        ----------
        simplex : list[int]
            Simplex to delete from the chain.

        Returns
        -------
        SignedChain
            Chain with the simplex removed in both orientations.
        """
        return SignedChain(signed_simplices= self.signed_simplices.difference({(tuple(simplex),1),(tuple(simplex),-1)}) )
    
    def unsigned(self) -> "SignedChain":
        """
        Return a new SignedChain where simplices that appear with opposite
        orientations cancel out.

        Returns
        -------
        SignedChain
            Chain without simplices that appear with both orientations.
        """
        # Aggregate orientations per underlying simplex.
        coeffs: Dict[tuple, int] = {}
        for simplex, orientation in self.signed_simplices:
            coeffs[simplex] = coeffs.get(simplex, 0) + int(orientation)

        cleaned: Set[tuple] = set()
        for simplex, c in coeffs.items():
            if c > 0:
                cleaned.add((simplex, 1))
            elif c < 0:
                cleaned.add((simplex, -1))
            # If c == 0, the +1 and -1 copies cancel.
        
        return SignedChain(
            signed_simplices=cleaned,
            active_start=self.active_start,
            active_end=self.active_end,
            interior_available=self.interior_available,
            interior=self.interior
        )

    def only_double_simplices(self) -> "SignedChain":
        """
        Return a new SignedChain where only simplices that appear with opposite
        orientations are preseverd.

        Returns
        -------
        SignedChain
            Chain with only simplices that appear with both orientations.
        """
        # aggregate orientations per underlying simplex
        coeffs: Dict[tuple, int] = {}
        for simplex, orientation in self.signed_simplices:
            coeffs[simplex] = coeffs.get(simplex, 0) + 1

        cleaned: Set[tuple] = set()
        for simplex, c in coeffs.items():
            if c == 2:
                cleaned.add((simplex, 1))
                cleaned.add((simplex, -1))
            elif c == 1:
                continue
            else: 
                raise ValueError("Each simplex should only appear once or twice.")
        
        return SignedChain(
            signed_simplices=cleaned,
            active_start=self.active_start,
            active_end=self.active_end,
        )

    def segments(self, point_cloud: NDArray):
        """
        Convert oriented edges in the chain to geometric segments.

        Parameters
        ----------
        point_cloud : ndarray
            Ambient coordinates for simplex vertices.

        Returns
        -------
        list[np.ndarray]
            List of 2xD arrays representing oriented edge segments.
        """
        segments = []
        for signed_simplex in self.signed_simplices:
            if signed_simplex[1]==1:
                segments.append(np.array(point_cloud[list(signed_simplex[0])]))
            else:
                segments.append(np.array(point_cloud[list(reversed(signed_simplex[0]))]))
        return segments
    
    def simplices(self, signed) -> list[list[int]]:
        if not signed:
            chain = self.unsigned()
        else:
            chain = self
        return [simplex for simplex, orientation in chain.signed_simplices]

    def dim(self):
        """Return the topological dimension of the simplices in this chain."""
        for signed_simplex in self.signed_simplices:
            return len(signed_simplex[0])-1
    
    def vertex_coordinates(self, point_cloud: NDArray, signed = True) -> NDArray[np.float64]:
        """
        Extract the coordinates of the vertices in this SignedChain.

        Parameters
        ----------
        point_cloud : ndarray, shape (n_points, dim)
            Ambient point cloud.
        signed : bool
            If True, use the stored signed simplices. If False, first cancel
            opposite-oriented copies via ``unsigned()``.

        Returns
        -------
        ndarray, shape (n_vertices, dim)
            Coordinates of the vertices in the chain.
        """
        vertex_indices: Set[int] = set()
        if signed: 
            signed_simplices = self.signed_simplices
        else:
            signed_simplices = self.unsigned().signed_simplices

        for signed_simplex in signed_simplices:
            simplex, _ = signed_simplex
            vertex_indices.update(simplex)

        coords = np.array([point_cloud[i] for i in sorted(vertex_indices)], dtype=float)
        return coords

@dataclass(slots=True)
class PFNode:
    """
    Node in the PersistenceForest graph.

    Each node stores a cycle representative and links to its parent and
    children in the forest. Optional diff fields store how to reconstruct cycle
    representatives and interiors when ``keep_simplex_diff=True``.
    """
    id: int # unique node identifier
    filt_val: float
    cycle: SignedChain | None
    children: set[int]                                    #ids of children
    parent: Optional[int] = None
    _is_inactive_leaf: bool = False #keeps track of leaves where root above leaves have been removed from active cycles
    _barcode_covered: int = 0

    _simplex_diff_available: bool = False       # True when simplex diffs were stored for this node.
    _interior_diff: set[tuple] | None = None     # oriented full-dimensional simplices, stored as (simplex, orientation)
    _codim1_simplex_diff: set[tuple] | None = None  # oriented codimension-one simplices to remove, stored as (simplex, orientation)
    # Cycle at node: union of child cycles plus boundaries from _interior_diff,
    # minus _codim1_simplex_diff.
    _barcode_interior_diff: set[tuple] | None = None  
    _barcode_codim1_simplex_diff: set[tuple] | None = None  

    def __repr__(self) -> str:
        return f"Node(id={self.id}, f={self.filt_val})"

class PFBar:
    """ 
    Persistence bar together with a progression of cycle representatives.

    For an ambient ``dim``-dimensional point cloud, these bars represent
    codimension-one homology classes. Each cycle representative has
    ``active_start`` and ``active_end`` attributes giving the interval on which
    this representative is active.
    The cycle reps are a strictly decreasing chain w.r.t. inclusion.
    """

    def __init__(self, 
                 birth: float, 
                 death: float, 
                 _node_progression: tuple[int,...], 
                 cycle_reps: list[SignedChain], 
                 is_max_tree_bar: Optional[bool]=None, 
                 root_id: Optional[int]=None):
        """
        Initialize a persistence bar together with its representative cycles.

        Parameters
        ----------
        birth : float
            Filtration value where the class is born.
        death : float
            Filtration value where the class dies.
        _node_progression : tuple[int, ...]
            Node ids (from leaves to root) describing where the representative changes.
        cycle_reps : list[SignedChain]
            Cycle representatives active on consecutive subintervals.
        is_max_tree_bar : bool | None
            True if this bar is the longest in its tree, False if truncated by
            another bar, None if unknown.
        root_id : int | None
            Id of the tree root that contains this bar.
        """
        self.birth = birth
        self.death = death
        self._node_progression = _node_progression #nodes saved as node_ids
        self.cycle_reps = cycle_reps
        self.is_max_tree_bar = is_max_tree_bar
        self.root_id = root_id


    def cycle_at_filtration_value(self, filt_val)->SignedChain:
        """
        Return the active representative cycle at a given filtration value.

        Parameters
        ----------
        filt_val : float
            Filtration value inside ``[birth, death)`` of the bar.

        Returns
        -------
        SignedChain
            Cycle representative active at ``filt_val``.

        Raises
        ------
        ValueError
            If ``filt_val`` lies outside the lifespan, no representative is
            active, or representatives were not stored (as in diff-only mode).
        """

        if filt_val < self.birth:
            raise ValueError(f"Filtration value {filt_val} is too small and not in lifespan of the bar")
        if filt_val >= self.death:
            raise ValueError(f"Filtration value {filt_val} is too large and not in lifespan of the bar")
        if not self.cycle_reps or any(cycle is None for cycle in self.cycle_reps):
            raise ValueError(
                "This bar has no stored cycle representative (possibly because "
                "PersistenceForest was built with diff_only_mode=True). "
                "Use forest.cycle_for_bar_at(bar, filt_val) instead."
            )

        if len(self._node_progression)==1:
            return self.cycle_reps[0]

        first = 0
        last = len(self.cycle_reps)-1
        best = None

        while first<=last:
            midpoint = (first+last) // 2

            if self.cycle_reps[midpoint].active_start <= filt_val:
                best = self.cycle_reps[midpoint]
                first = midpoint+1
            else:
                last = midpoint-1

        if best == None:
            raise ValueError(f"Binary search in barcode returned {None}, check if bar is empty list")
        elif best.active_start>filt_val or best.active_end<= filt_val:
            raise ValueError("Output of binary search incorrect, loop not active at filtration value. Check correctness of loop_at_filtration method.")
        
        return best
    
    def lifespan(self):
        """Returns lifespan of bar"""
        return self.death - self.birth
    
class PersistenceForest:
    """
    Compute and store cycle progressions in forest format.

    For an ambient ``dim``-dimensional point cloud, the forest tracks
    codimension-one cycle representatives and their barcode. The default
    filtration is the alpha complex; an ordered filtration can also be supplied.
    """

    def __init__(self, 
                 point_cloud,
                 reduce: bool = True,
                 compute_barcode: bool = True,
                 print_info: bool = False,
                 keep_simplex_diff: bool = False,
                 compute_interior: bool = False,
                 diff_only_mode: bool = False,
                 filtration_tol: float = 1e-12,
                 filtration: Iterable[tuple[Sequence[int], float]] | None = None,
                 ):
        """
        Build a PersistenceForest from a point cloud and a filtration.

        Parameters
        ----------
        point_cloud : array-like, shape (n_points, dim)
            Coordinates of the input point set.
        reduce : bool
            If True, collapse parent-child pairs whose filtration values differ
            by at most ``filtration_tol``, then split branching roots into
            separate trees.
        compute_barcode : bool
            If True, compute and store the barcode after building the forest.
        print_info : bool
            If True, print timing information during construction.
        keep_simplex_diff : bool
            If True, store simplex additions/removals on nodes so cycle
            representatives and interiors can be reconstructed from diffs.
        compute_interior : bool
            If True, reconstruct cycle representatives with their interior
            simplices. Requires ``keep_simplex_diff=True``.
        diff_only_mode : bool
            If True, represent cycle progressions using stored simplex
            additions and removals. This enables ``keep_simplex_diff``
            automatically and is incompatible with ``compute_interior=True``.
        filtration_tol : float
            Absolute numerical resolution for parent-child reduction. 
            Differences at or below this tolerance are ignored and short bars may disappear.
        filtration : iterable of (sequence of int, float), optional
            Ordered simplex-filtration pairs. 
            If None, construct the alpha filtration from ``point_cloud``. 
            Geometric embeddedness and contractibility of the terminal complex are required by the algorithm 
            but are not verified for a supplied filtration.
        """
        self.point_cloud = validate_point_cloud(point_cloud)
        self.filtration_tol = float(filtration_tol)
        if self.filtration_tol < 0 or not math.isfinite(self.filtration_tol):
            raise ValueError("filtration_tol must be a finite non-negative number")

        #check if point cloud has correct shape
        self.dim = self.point_cloud.shape[1]
        if print_info:
            print(f'dimension = {self.dim}')

        self._node_id = itertools.count(1)         #used to assign unique id to each node in the forest
        self._cycle_id = itertools.count(1)
        self.nodes: Dict[int, PFNode] = {}
        self.cycles: Dict[int, SignedChain] = {}

        self._active_node_ids: set[int] = set()               #used for bookkeeping of active nodes in forest computation algorithm
        self.roots: set[int]  = set()                 #List of roots of trees in the forest

        self.levels: list[float] = []               #Critical filtration values, might give duplicates in current implementation

        self._is_alpha_filtration = filtration is None
        if filtration is None:
            start = time.perf_counter()
            self.simplex_tree = gd.AlphaComplex(points=self.point_cloud).create_simplex_tree(output_squared_values=False)
            filtration = self.simplex_tree.get_filtration()
            alpha_complex_time = time.perf_counter()-start
            if print_info:
                print(f"Alpha filtration generated in {alpha_complex_time}")
        else:
            start = time.perf_counter()
            filtration = _validate_filtration(filtration, len(self.point_cloud))
            filtration_verification_time = time.perf_counter()-start
            if print_info:
                print(f"Filtration order verified in {filtration}")
            warnings.warn(
                "The persistence-forest algorithm requires an embedded and contractible terminal complex;"
                "these conditions are not verified for a manual filtration.",
                UserWarning,
                stacklevel=2,
            )

        start = time.perf_counter()
        # Extract s filtration up to order d
        self.filtration =  [(simplex,filt_val) for simplex, filt_val in filtration if len(simplex) >= self.dim] #keep simplices up to codim 1
        filtration_time = time.perf_counter()-start
        if print_info:
            print(f"Filtration processed in {filtration_time}")

        self.barcode: set[PFBar] = set()
        self._barcode_computed = False

        self.landscape_families: Dict[str, Any] = {}
        self.barcode_functionals: Dict[str, Any] = {}

        if diff_only_mode and compute_interior:
            raise ValueError("Cannot set diff_only_mode=True and compute_interior=True at the same time.")
        if diff_only_mode and not keep_simplex_diff:
            print("Setting keep_simplex_diff=True since diff_only_mode=True ")
            keep_simplex_diff=True
        if compute_interior and not keep_simplex_diff:
            print("Setting keep_simplex_diff=True since compute_interior=True ")
            keep_simplex_diff=True
        self.keep_simplex_diff = keep_simplex_diff
        self.diff_only_mode = diff_only_mode
        self.compute_interior = compute_interior

        self._compute_forest(print_info = print_info)

        self.reduced = reduce

        if reduce:
            self._reduce_forest(print_info = print_info)
   
        # Compute where each cycle is active.
        if not self.diff_only_mode:
            self._compute_loop_activity()

        if compute_barcode:
            if self.keep_simplex_diff:
                self.compute_barcode_diff(print_info=print_info)
            else:
                self.compute_barcode_cycles(print_info = print_info)

        if compute_interior: #we should probably remove that feature, the interior can be very quickly collected from the barcode interior diff sequence
            self._add_interior_to_barcode(print_info = print_info)


        return

    # ---------- builders ---------


    def add_leaf(self, simplex: List[int], filt_val: float, orientation: int):
        """
        Create a new leaf node for a full-dimensional simplex.

        In the reverse-filtration algorithm this corresponds to the death of a
        codimension-one homology class; the new cycle is the signed boundary of
        ``simplex``.

        Parameters
        ----------
        simplex : list[int]
            Vertices of the full-dimensional simplex being added. It has
            length ``self.dim + 1``.
        filt_val : float
            Filtration value where the simplex enters.
        orientation : int
            Orientation (+/-1) of the simplex in the complex.

        Returns
        -------
        PFNode
            Newly created leaf node.
        """

        nid = next(self._node_id)

        if not self.diff_only_mode:
            new_cycle = SignedChain(signed_simplices=signed_boundary(simplex=simplex,orientation=orientation))
        else:
            new_cycle = None

        if self.keep_simplex_diff:
            new_node = PFNode(id=nid,
                              filt_val=filt_val, 
                              children=set(), 
                              cycle=new_cycle, 
                              _simplex_diff_available = True,
                              _interior_diff = {(key(simplex=simplex), orientation)},
                              _codim1_simplex_diff = None)
        else: 
            new_node = PFNode(id=nid,filt_val=filt_val, children=set(), cycle=new_cycle, _simplex_diff_available = False)

        self.nodes[nid]=new_node
        self._active_node_ids.add(nid)  # roots are active nodes; at termination they are the roots of the forest

        self.levels.append(filt_val)

        return new_node
    
    def make_root(self, node: PFNode, filt_val: float):
        """
        End a tree by creating a root parent for an active node.

        In the reverse-filtration algorithm this corresponds to the birth of a
        codimension-one homology class.

        Parameters
        ----------
        node : PFNode
            Child node that becomes the child of the new root.
        filt_val : float
            Filtration value at which the root is created.
        """
        nid = next(self._node_id)

        self._active_node_ids.remove(node.id)
        node.parent = nid #new root node is parent of input node

        if self.keep_simplex_diff:
            root_node = PFNode(id=nid, 
                               filt_val=filt_val, 
                               cycle=node.cycle, 
                               children={node.id},
                               _simplex_diff_available = True,
                               _interior_diff = None,
                               _codim1_simplex_diff = None)
        else:
            root_node = PFNode(id=nid, filt_val=filt_val, cycle=node.cycle, children={node.id}, _simplex_diff_available = False)


        self.nodes[nid]=root_node
        self.roots.add(root_node.id)

        #set all leaves below root as inactive
        leaf_ids = self.leaves_below_node(node=root_node)
        for leaf_id in leaf_ids:
            self.nodes[leaf_id]._is_inactive_leaf=True

        self.levels.append(filt_val)

        return

    def merge_nodes(self, node1: PFNode, node2: PFNode, simplex: List[int], filt_val: float):
        """ 
        Create a parent node by merging two active child nodes.

        The parent cycle is obtained by unioning the child cycles and removing
        both orientations of ``simplex``. In the reverse-filtration algorithm,
        this records a split event and creates a new barcode branch.

        Parameters
        ----------
        node1, node2 : PFNode
            Child nodes that are merged.
        simplex : list[int]
            Codimension-one simplex at which the two children cycles merge.
        filt_val : float
            Filtration value of the merge event.
        """

        nid = next(self._node_id)
        node1.parent = nid
        node2.parent = nid

        if not self.diff_only_mode:
            parent_cycle = merge_at_simplex(cycle1 = node1.cycle, cycle2=node2.cycle,  simplex=simplex) 
        else:
            parent_cycle = None

        if self.keep_simplex_diff:
            parent_node = PFNode(id=nid, 
                                 filt_val=filt_val, 
                                 children={node1.id,node2.id}, 
                                 cycle=parent_cycle,
                                 _simplex_diff_available = True,
                                 _interior_diff = None,
                                 _codim1_simplex_diff = {(key(simplex),1),(key(simplex),-1)})
        else:
            parent_node = PFNode(id=nid, filt_val=filt_val, children={node1.id,node2.id}, cycle=parent_cycle, _simplex_diff_available = False)
        self.nodes[nid]=parent_node
        
        self._active_node_ids.add(nid)
        self._active_node_ids.remove(node1.id)
        self._active_node_ids.remove(node2.id)

        self.levels.append(filt_val)

        return
    
    def update_node(self, node: PFNode, simplex: List[int], filt_val:float):
        """
        Create a parent node for an active node whose cycle changes.

        The updated cycle is obtained by removing both orientations of
        ``simplex`` from ``node.cycle``.

        Parameters
        ----------
        node : PFNode
            Node whose representative is being updated.
        simplex : list[int]
            Codimension-one simplex to remove from the representative.
        filt_val : float
            Filtration value of the update event.
        """

        if not self.diff_only_mode:
            updated_cycle = node.cycle.cancel_simplex(simplex=simplex)
        else: updated_cycle = None

        nid = next(self._node_id)
        node.parent=nid

        if self.keep_simplex_diff:
            update_node = PFNode(id=nid, 
                                 filt_val=filt_val, 
                                 children={node.id},
                                 cycle = updated_cycle,
                                 _simplex_diff_available = True,
                                 _interior_diff = None,
                                 _codim1_simplex_diff = {(key(simplex),1),(key(simplex),-1)})
        else:
            update_node = PFNode(id=nid, filt_val=filt_val, children={node.id},cycle = updated_cycle, _simplex_diff_available = False)

        self.nodes[nid]=update_node

        self._active_node_ids.add(nid)
        self._active_node_ids.remove(node.id)

        self.levels.append(filt_val)

        return
    
    
    # ----- compute the forest ----------


    def _update_node_list(self, node_id_list: List[int]) -> List[PFNode]:
        """Return current root ancestors for ``node_id_list``."""
        L=[]
        for id in node_id_list:
            if not self.nodes[id]._is_inactive_leaf:
                active_node = self.get_root(self.nodes[id])
                L.append(active_node)
        return L

    def _compute_forest(self, print_info: bool = False):
        """ 
        Compute the persistence forest from the alpha-complex filtration.

        Parameters
        ----------
        print_info : bool
            If True, print timing information.
        """

        loop_forest_start = time.perf_counter()

        face_cycle_dict = {}

        #simplices is already ordered in ascending order by number of simplices 
        for simplex, filt_val in reversed(self.filtration):
            #print("simplex", simplex)
            #print("active_node_ids",self._active_node_ids)
            
            if len(simplex) == self.dim+1:
                if self._is_alpha_filtration:
                    orientation = _alpha_simplex_orientation(simplex=simplex, point_cloud=self.point_cloud)
                else:
                    orientation = simplex_orientation(simplex=simplex, point_cloud=self.point_cloud)

                new_node = self.add_leaf( simplex=simplex, filt_val=filt_val, orientation = orientation)

                faces = list(itertools.combinations(simplex, len(simplex)-1 ) )
                for face in faces:
                    if key(face) in face_cycle_dict:
                       face_cycle_dict[key(face)].append(new_node.id)
                    else:
                        face_cycle_dict[key(face)] = [new_node.id]

            elif len(simplex) == self.dim:
                #face_cycle_dict[simplex] contains nodes induced by cofaces of simplex
                # can be of the form [],[l1], [l1,l2], [l1,l1]

                #If key exists, get its value and remove it
                #if key does not exists, get []
                L_tmp_ids = face_cycle_dict.pop(key(simplex), [])

                # find nodes corresponding to cofaces, find active nodes above leaves induced by cofaces, 
                # we remove construction roots since they are not active anymore
                L = self._update_node_list(L_tmp_ids)


                #if no cycle contains simplex, nothing happens
                if len(L) == 0:
                    continue

                #if cycle is only contained in a single loop and appears only once in that loop once, remove that loop from the active loops 
                elif len(L) == 1:
                    self.make_root(node=L[0],filt_val=filt_val)

                    continue

                elif len(L) == 2 and L[0]!=L[1]: 
                    self.merge_nodes( node1=L[0], node2=L[1], simplex =simplex, filt_val=filt_val)
                    """if not loop_in_filtration_check(parent_loop.vertex_list, simplex_tree=self.simplex_tree, filt_value=filt_val):
                            print('edge', simplex)
                            print('edge dict entry')
                            print('filtration value', filt_val)
                            print(f'first loop', L[0].cycle)
                            print(f'second loop', L[1].cycle)
                            raise ValueError("Loop not in simplex, Loop concat Case")"""


                elif len(L) == 2 and L[0]==L[1]:
                    #Same simplex is contained in a cycle in both orientations -> we remove it from the the cycle
                    self.update_node(node=L[0], simplex=simplex, filt_val=filt_val)
                    """if not loop_in_filtration_check(vertex_loop, simplex_tree=self.simplex_tree, filt_value=filt_val):
                                print('edge', simplex)
                                print(f'starting loop', L[0].loop)
                                print(f'outer loop', vertex_loop)
                                raise ValueError("Loop not in simplex, Tiebreak Case")"""
                    
                else:
                    print(L)
                    print(simplex)
                    raise ValueError("Error, L is of the wrong form")

        loop_forest_time = time.perf_counter() - loop_forest_start
        if print_info:
            print(f"Forest succesfully computed in {loop_forest_time} sec")

        return


    # ----- methods to work with the forest

    def active_nodes_at(self, filt_val: float) -> List[PFNode]:
        """
        Return nodes active at a given filtration value.

        A non-root node is active at ``r`` if ``node.filt_val > r`` and its
        parent has filtration value ``<= r``.

        Parameters
        ----------
        filt_val : float
            Filtration value to query.

        Returns
        -------
        list[PFNode]
            Active nodes sorted by decreasing node filtration value and then id.
        """
        nodes = self.nodes

        active: List[PFNode] = []
        for n in nodes.values():
            if n.filt_val <= filt_val:
                continue
            if n.parent == None:
            # all children must exist and be strictly above alpha
                continue
            else:
                parent = nodes[n.parent]
                if parent.filt_val > filt_val:
                    continue

            active.append(n)
        
        # deterministic order: higher filt_val first, then id
        active.sort(key=lambda n: (-n.filt_val, n.id))
        return active

    def active_cycles_at(self, filt_val: float) -> List[SignedChain]:
        """Return active cycle representatives at ``filt_val``."""
        if self.diff_only_mode:
            if not self._barcode_computed:
                raise RuntimeError("Call compute_barcode() before querying cycles in diff_only_mode")
            return [
                self.cycle_for_bar_at(bar, filt_val)
                for bar in self.active_bars_at(filt_val)
            ]

        active_nodes = self.active_nodes_at(filt_val=filt_val)
        return [node.cycle for node in active_nodes]

    def leaves_below_node(self, node: PFNode) -> set[int]:
        """Return ids of all descendant leaves below ``node``."""
        leaf_ids: set[int] = set()
        stack = [node.id]

        while stack:
            vid = stack.pop()
            children_ids = self.nodes[vid].children

            if not children_ids:
                leaf_ids.add(vid)
            else:
                stack.extend(children_ids)

        return leaf_ids

    def leaf_to_node_path(self, leaf: PFNode, node: PFNode) -> List[int]:
        """Return node ids on the path from ``leaf`` up to ancestor ``node``."""
        path = [leaf.id]

        active_node = leaf
        while active_node.parent != None:
            active_node = self.nodes[active_node.parent]
            path.append(active_node.id)
            if active_node.id == node.id:
                return path

        if active_node.id != node.id:
            raise ValueError(f"Node {node} is not above leaf {leaf}")

        return path

    def node_to_leaf_path(self, leaf: PFNode, node: PFNode) -> List[int]:
        """Return node ids on the path from ancestor ``node`` down to ``leaf``."""
        return list(reversed(self.leaf_to_node_path(leaf=leaf, node=node)))

    def get_root(self, node: PFNode) -> PFNode:
        """Return the highest ancestor of ``node`` with no parent."""
        while node.parent != None:
                    pid = node.parent
                    node = self.nodes[pid]

        return node


    # ----- reduce forest (collapses trivial edges which happen at the same filtration value) -------------

    def _collapse_parent_child(self, parent: PFNode, child: PFNode):
        """
        Collapse a parent-child pair into the parent node.

        Intended for pairs whose filtration values agree up to
        ``self.filtration_tol``. The parent node is kept; the child is removed
        and its children are re-parented to ``parent``.
        """

        parent.children.remove(child.id)
        parent.children.update(child.children)

        #re-parent grandchildren
        for gcid in child.children:
            self.nodes[gcid].parent = parent.id

        #remove child node from forest
        del self.nodes[child.id]

        #update node simplex diffs
        if self.keep_simplex_diff:

            parent._interior_diff = union_optional_sets(parent._interior_diff, child._interior_diff)
            parent._codim1_simplex_diff = union_optional_sets(parent._codim1_simplex_diff, child._codim1_simplex_diff)

        #if parent is now isolated point in forest, delete it from forest completely
        if len(parent.children)==0 and parent.parent == None:
            del self.nodes[parent.id]
            self.roots.remove(parent.id)

        return

    def _reduce_forest(self, print_info: bool = False):
        """
        Reduce the forest by collapsing every parent-child pair whose
        filtration values differ by at most ``self.filtration_tol``.

        Collapse rule for an edge (parent p, child c) with
        p.filt_val <= c.filt_val <= p.filt_val + self.filtration_tol:
        - Keep the *parent* node p (its cycle stays as-is).
        - Remove the child node c from the forest.
        - The parent of the resulting (collapsed) node remains p.parent (i.e., the
            parent of the original parent), if any.
        - Children of the resulting node are the union of p.children and c.children,
            minus the removed child c itself.
        - For every grandchild g in c.children, set g.parent = p.id.
        Repeats until no collapsible edges remain.

        Finally, normalize roots so that branches born simultaneously belong
        to separate trees, each with its child's cycle as root representative.

        Parameters
        ----------
        print_info : bool
            If True, print timing information and node counts.
        """
        if print_info:
            print("Reducing the forest")
        reduction_start = time.perf_counter()

        collapses = 0

        if print_info:
            print(f"Number of nodes before reduction: {len(self.nodes.keys())}")

        #iterate over snapshot of the nodes in the tree, the nodes dict might be changed each iteration
        node_list = list(self.nodes.values())

        for p in node_list:

            # p might have been deleted as a child in a previous iteration of this outer loop
            if p.id not in self.nodes.keys():
                print("continue case")
                continue

            for cid in p.children.copy():
                child = self.nodes[cid]
                if child.filt_val < p.filt_val:
                    raise ValueError(
                        f"Invalid parent-child filtration order: "
                        f"parent {p.id} has filt_val={p.filt_val}, "
                        f"child {child.id} has filt_val={child.filt_val}"
                    )

                if child.filt_val <= p.filt_val + self.filtration_tol:
                    self._collapse_parent_child(parent=p, child=child)
                    collapses += 1

        self._normalize_roots()

        reduction_time = time.perf_counter() - reduction_start
        if print_info:
            print(f"Reduction complete in {reduction_time} sec")
            print(f"Number of nodes after reduction: {len(self.nodes.keys())}")
        
        return

    def _normalize_roots(self) -> None:
        """Give each surviving root one child and that child's representative.

        Notes
        -----
        Called after edge collapse and before activity/barcode computation.
        A branching root represents a split at birth, so each child receives
        a separate root at the original birth value. The smallest child ID
        retains the existing root; other children receive fresh root IDs.
        Non-root node order is preserved for barcode tie-breaking.

        Root diffs are empty because a root represents exactly its child,
        including in diff-only mode, where both stored cycles are ``None``.
        Existing unary roots are normalized too, since collapse can change
        their child. Repeating this operation leaves the forest unchanged.
        """
        for root_id in sorted(self.roots):
            root = self.nodes[root_id]
            child_ids = sorted(root.children)
            for index, child_id in enumerate(child_ids):
                child = self.nodes[child_id]
                if index == 0:
                    child_root = root
                else:
                    new_id = next(self._node_id)
                    child_root = PFNode(
                        id=new_id, filt_val=root.filt_val,
                        cycle=child.cycle, children={child_id},
                    )
                    self.nodes[new_id] = child_root
                    self.roots.add(new_id)

                child_root.children = {child_id}
                child_root.cycle = child.cycle
                child_root._simplex_diff_available = self.keep_simplex_diff
                child_root._interior_diff = None
                child_root._codim1_simplex_diff = None
                child_root._barcode_interior_diff = None
                child_root._barcode_codim1_simplex_diff = None
                child.parent = child_root.id

    # ------ Add active period of each cycle ----------

    def _node_activity(self, node):
        """Return ``(active_start, active_end)`` for a node's cycle."""
        if node.parent == None:
            return node.filt_val, node.filt_val

        parent = self.nodes[node.parent]
        active_start = parent.filt_val
        active_end = node.filt_val
        return active_start, active_end

    def _compute_loop_activity(self):
        """Annotate each non-root node cycle with its active interval."""

        for node in self.nodes.values():

            if node.parent == None:
                continue
            
            parent = self.nodes[node.parent]
            node.cycle.active_end = node.filt_val
            node.cycle.active_start = parent.filt_val

        return

    # ----- Compute barcode sequence ---------

    def compute_barcode_cycles(self, print_info: bool = False):
        """
        Compute the barcode from the forest structure.

        Parameters
        ----------
        print_info : bool
            If True, print timing information.

        Notes
        -----
        Iterates over leaves, walks to the root (or first covered node), and
        records the sequence of representatives. Bars are stored in
        ``self.barcode``.
        """
        
        if self._barcode_computed:
            raise RuntimeError("Barcode computation has already been called for this forest")
        if print_info:
            print("Computing Barcode")
        barcode_start = time.perf_counter()

        #dict should be ordered with filtration values decreasing since nodes are added in that order
        if not are_dict_keys_sorted(self.nodes):
            raise ValueError("Node dict keys are not sorted. This should not happen. Easy fix: sort keys in compute_barcode function (currently not implemented)")
    

        for id, node in self.nodes.items():
            #every barcode starts at leaf
            if len(node.children)>0:
                continue

            death = node.filt_val
            node_id_progession = [id]
            cycle_progression = [node.cycle]
            node._barcode_covered += 1
            is_max_tree_bar = True
            root_id = self.get_root(node).id

            if node.parent == None:
                raise ValueError("Leaf has no Parent, this should not happen")
            else:
                parent = self.nodes[node.parent]

            #walk up forest until a root or an already _barcode_covered node is discovered
            while parent.parent is not None:
                #check if parent node has already been covered by leaf with larger filtration value
                if parent._barcode_covered != 0:
                    is_max_tree_bar = False
                    break

                node_id_progession.append(parent.id)
                cycle_progression.append(parent.cycle)
                parent._barcode_covered += 1

                #move to parent of parent
                parent = self.nodes[parent.parent]

            birth = parent.filt_val


            #reverse lists to get progression which is ascending with respect to filtration value
            bar = PFBar(birth=birth,
                      death=death, 
                      _node_progression = tuple(reversed(node_id_progession)), 
                      cycle_reps=list(reversed(cycle_progression)), 
                      is_max_tree_bar=is_max_tree_bar,
                      root_id=root_id)
            self.barcode.add(bar)
 

        barcode_time = time.perf_counter() - barcode_start
        if print_info:
            print(f"Barcode computation completed in {barcode_time} sec")
        self._barcode_computed = True
        return

    def compute_barcode_diff(self, print_info: bool = False):
        """
        Compute the barcode from the forest structure using stored node diffs.

        Parameters
        ----------
        print_info : bool
            If True, print timing information.

        Notes
        -----
        Iterates over leaves in reverse node order, walks to the root or to a
        merge node with an undiscovered branch, and records the sequence of
        representatives. When ``keep_simplex_diff=True``, accumulated barcode
        diffs are stored on merge nodes for later reconstruction of cycle
        representatives with interiors. Bars are stored in ``self.barcode``.
        """
        if self._barcode_computed:
            raise RuntimeError("Barcode computation has already been called for this forest")
        
        if print_info:
            print("Computing Barcode")
        barcode_start = time.perf_counter()

        #dict should be ordered with filtration values decreasing since nodes are added in that order
        if not are_dict_keys_sorted(self.nodes):
            raise ValueError("Node dict keys are not sorted. This should not happen. Easy fix: sort keys in compute_barcode function (currently not implemented)")
    

        for id, node in reversed(self.nodes.items()):
            #every barcode starts at leaf
            if node.children:
                continue

            death = node.filt_val
            node_id_progession = [id]
            cycle_progression = [node.cycle]
            node._barcode_covered += 1
            is_max_tree_bar = True
            root_id = self.get_root(node).id

            # Defer unions until we know whether this bar ends at a merge.
            # Root-reaching bars never need an accumulated diff.
            barcode_diff_sources = [(node._interior_diff, node._codim1_simplex_diff)]

            if node.parent == None:
                raise ValueError("Leaf has no Parent, this should not happen")
            else:
                parent = self.nodes[node.parent]

            #walk up forest until a root or a merge node with node._barcode_covered < number of children
            while parent.parent is not None:
                #check if parent node still has undiscovered leaves
                if parent._barcode_covered < len(parent.children) - 1:
                    parent._barcode_covered += 1
                    is_max_tree_bar = False

                    break

                if self.keep_simplex_diff:
                    barcode_diff_sources.append((parent._interior_diff, parent._codim1_simplex_diff))

                    if parent._barcode_covered != 0:
                        barcode_diff_sources.append((parent._barcode_interior_diff, parent._barcode_codim1_simplex_diff))

                node_id_progession.append(parent.id)
                cycle_progression.append(parent.cycle)
                parent._barcode_covered += 1

                #move to parent of parent
                parent = self.nodes[parent.parent]

            birth = parent.filt_val

            if self.keep_simplex_diff and not is_max_tree_bar:
                # Each merge owns its accumulators: update them without copying
                # growing sets or mutating any source node/descendant merge.
                for interior_diff, codim1_simplex_diff in barcode_diff_sources:
                    if interior_diff is not None:
                        if parent._barcode_interior_diff is None:
                            parent._barcode_interior_diff = set()
                        parent._barcode_interior_diff.update(interior_diff)
                    if codim1_simplex_diff is not None:
                        if parent._barcode_codim1_simplex_diff is None:
                            parent._barcode_codim1_simplex_diff = set()
                        parent._barcode_codim1_simplex_diff.update(codim1_simplex_diff)


            #reverse lists to get progression which is ascending with respect to filtration value
            bar = PFBar(birth=birth,
                      death=death, 
                      _node_progression = tuple(reversed(node_id_progession)), 
                      cycle_reps=list(reversed(cycle_progression)), 
                      is_max_tree_bar=is_max_tree_bar,
                      root_id=root_id)
            self.barcode.add(bar)
 

        barcode_time = time.perf_counter() - barcode_start
        if print_info:
            print(f"Barcode computation completed in {barcode_time} sec")
        self._barcode_computed = True
        return

    def compute_barcode(self,  print_info: bool = False):

        if self.keep_simplex_diff:
            self.compute_barcode_diff(print_info=print_info)
        else:
            self.compute_barcode_cycles(print_info=print_info)

        return

    def iter_bar_cycle_reps(self, bar: PFBar) -> Iterator[SignedChain]:
        """Yield iterator of representatives of a bar in descending filtration order.

        Normal mode yields stored representatives; 
        diff-only mode reconstructs boundaries and interiors with independent simplex sets.

        Raises
        ------
        ValueError
            On iteration, if the bar is foreign or required diffs are missing.
        """
        if bar not in self.barcode:
            raise ValueError("Bar is not in barcode of forest")

        if not self.diff_only_mode:
            yield from reversed(bar.cycle_reps)
            return

        interior = set()
        simplices = set()
        for nid in reversed(bar._node_progression):
            node = self.nodes[nid]
            if not node._simplex_diff_available:
                raise ValueError("node._simplex_diff_available is not available; this should not happen")

            active_start, active_end = self._node_activity(node)
            simplices = update_chain_with_diff(
                signed_simplices=simplices,
                interior_diff=node._barcode_interior_diff,
                codim1_simplex_diff=node._barcode_codim1_simplex_diff,
            )
            simplices = update_chain_with_diff(
                signed_simplices=simplices,
                interior_diff=node._interior_diff,
                codim1_simplex_diff=node._codim1_simplex_diff,
            )
            if node._interior_diff is not None:
                interior.update(node._interior_diff)
            if node._barcode_interior_diff is not None:
                interior.update(node._barcode_interior_diff)

            yield SignedChain(
                signed_simplices=simplices.copy(),
                active_start=active_start,
                active_end=active_end,
                interior_available=True,
                interior=interior.copy(),
            )

    def cycle_for_bar_at(self, bar: PFBar, filt_val: float) -> SignedChain:
        """Return a bar's representative active at a filtration value.

        Stored representatives are used in normal mode. In diff-only mode,
        replay the bar's simplex diffs from death toward birth and return the
        first representative active on ``[active_start, active_end)``.

        Parameters
        ----------
        bar : PFBar
            Bar belonging to this forest.
        filt_val : float
            Filtration value in ``[bar.birth, bar.death)``.

        Returns
        -------
        SignedChain
            Representative active at ``filt_val``.
        """
        if bar not in self.barcode:
            raise ValueError("Bar is not in barcode of forest")
        if filt_val < bar.birth or filt_val >= bar.death:
            raise ValueError(f"Filtration value {filt_val} is not in the bar's lifespan")
        if not self.diff_only_mode:
            return bar.cycle_at_filtration_value(filt_val)

        for cycle_rep in self.iter_bar_cycle_reps(bar):
            if cycle_rep.active_start <= filt_val < cycle_rep.active_end:
                return cycle_rep
        raise ValueError(f"Filtration value is in lifespan but no cycle representative was found; this should not happen")

    # ----- Interior computation and activity ------

    def _add_interior_to_bar(self, bar: PFBar):
        """
        Adds an ``interior`` set containing accumulated full-dimensional simplices to each SignedChain in bar, 
        and sets ``interior_available=True``.

        Raises
        ------
        ValueError
            If any node in the progression does not have simplex diffs.
        """

        if self.diff_only_mode:
            raise ValueError("Saving interiors is not possible with diff_only_mode=True")

        interior = set()
        simplices = set()

        for nid in reversed(bar._node_progression):
            node = self.nodes[nid]

            if not node._simplex_diff_available:
                raise ValueError("set PersistenceForest(..., keep_simplex_diff=True)")

            if node._interior_diff is not None:
                interior.update(node._interior_diff)
            if node._barcode_interior_diff is not None:
                interior.update(node._barcode_interior_diff)

            if node.cycle is None:
                raise ValueError(f"Node with id {node.id} has node.cycle = None. This should not happen.")
            
            node.cycle.interior = interior.copy()
            node.cycle.interior_available = True

        return

    def _add_interior_to_barcode(self,print_info: bool =False):
        """
        Replace barcode cycle representatives by diff-reconstructed chains.

        Parameters
        ----------
        print_info : bool
            If True, print timing information.

        Notes
        -----
        Requires the forest to have been built with ``keep_simplex_diff=True``.
        The reconstructed representatives carry accumulated interior simplex
        data used by ``interior_simplex_activity``.
        """
        if print_info:
            print("Computing interior of cycle reps")
        interior_start = time.perf_counter()

        for bar in self.barcode:
            self._add_interior_to_bar(bar)
        
        interior_end = time.perf_counter()-interior_start
        if print_info:
            print(f"interior of cycle reps computed in {interior_end}")

        return

    def interior_simplex_activity(self) -> dict[tuple[int, ...], list[tuple[PFBar, float, float]]]:
        """
        Return active interior intervals for full-dimensional simplices.

        The return value maps each unsigned full-dimensional simplex to a list
        of ``(bar, active_start, active_end)`` tuples. The interval is the
        half-open filtration range where the simplex is in the interior of the
        active cycle representative for that bar.

        Returns
        -------
        dict[tuple[int, ...], list[tuple[PFBar, float, float]]]
            Mapping from simplex keys to bars and active intervals.

        Notes
        -----
        Requires ``keep_simplex_diff=True``.
        """
        if not self.keep_simplex_diff:
            raise ValueError("Construct with keep_simplex_diff=True to query interior activity")
        if not self._barcode_computed:
            raise RuntimeError("Barcode has not been computed; call compute_barcode() first")

        activity = defaultdict(list)

        for bar in self.barcode:
            active_end_by_simplex: dict[tuple[int, ...], float] = {}
            for node_id in reversed(bar._node_progression):
                node = self.nodes[node_id]
                if not node._simplex_diff_available:
                    raise ValueError(f"Interior simplex diffs are unavailable for node {node_id}")

                # The first occurrence in descending order is the last active
                # representative in forward time, including merged branches.
                for interior_diff in (node._interior_diff, node._barcode_interior_diff):
                    if interior_diff is not None:
                        for simplex, _orientation in interior_diff:
                            active_end_by_simplex.setdefault(key(simplex), node.filt_val)

            for simplex_key, active_end in active_end_by_simplex.items():
                activity[simplex_key].append(
                    (bar, bar.birth, active_end)
                )

        return dict(activity)

    # ----- Useful barcode functions --------

    def max_bar(self)-> PFBar:
        """Return the bar with the longest lifespan."""
        return max(self.barcode, key=lambda bar: bar.lifespan())
    
    def longest_bars(self,k:int) -> List[PFBar]:
        """Return the ``k`` longest bars in descending lifespan order."""
        return sorted(self.barcode, key=lambda bar: bar.lifespan(), reverse=True)[0:k]
    
    def active_bars_at(self, filt_val:float):
        """Return bars whose lifespan contains ``filt_val``."""
        return [bar for bar in self.barcode if (bar.birth<=filt_val and bar.death>filt_val)]

    # ------ extract cycle representatives ---------

    def cycle_reps_at(self, filt_val: float, min_bar_length:float = 0) -> List[SignedChain]:
        """Return cycle representatives active at ``filt_val``."""
        active_bars = self.active_bars_at(filt_val=filt_val)
        cycles = [self.cycle_for_bar_at(bar, filt_val) for bar in active_bars if bar.lifespan()>=min_bar_length]
        return cycles

    def _active_bars_with_cycles_at(
        self,
        filt_val: float,
        min_bar_length: float = 0.0,
    ) -> List[Tuple["PFBar", SignedChain]]:
        """Return active bars paired with their cycles at ``filt_val``."""
        active = []
        for bar in self.barcode:
            if bar.lifespan() < min_bar_length:
                continue
            if bar.birth <= filt_val < bar.death:
                active.append((bar, self.cycle_for_bar_at(bar, filt_val)))
        return active

    def barcode_cycle_reps(self, relative_position=0.1, min_bar_length: float = 0) -> List[SignedChain]:
        """
        Return the list of cycle representatives for all bars in the barcode.

        Parameters
        ----------
        relative_position : float
            Relative position in the barcode (between 0 and 1).
        min_bar_length : float
            Minimum lifespan of bars to consider.

        Returns
        -------
        list[SignedChain]
            Cycle representatives for all bars in the barcode.
        """
        if relative_position < 0 or relative_position >= 1:
            raise ValueError("relative_position must be in [0,1)")

        # Get all bars in the barcode
        all_bars = sorted(list(self.barcode), key=lambda bar: bar.lifespan(), reverse=True)
        
        # Select bars based on relative position and minimum bar length
        selected_bars = [bar for bar in all_bars if bar.lifespan() >= min_bar_length]
        
        # Compute cycle representatives for each selected bar
        cycles = [self.cycle_for_bar_at(bar, bar.birth + (bar.lifespan() * relative_position)) for bar in selected_bars]
        
        return cycles

    # ------ generate color scheme  ---------

    def _build_color_map_forest(self, seed: Optional[int] = 39, start_color: Optional[str] = "#ff7f0e",):
        """
        Computes a color map which assign a color to each bar in the barcode. 
        Bars in same tree will have similiar colors. 
        Saved as a dictionary {bar: "#RRGGBB"} in self.color_map_forest
        Based on json

        Parameters
        ----------
        seed : int | None
            Random seed to make the palette repeatable.
        start_color : str | None
            Preferred color to start the palette with (hex).
        """

        from .color_scheme import color_map_for_bars

        ordered_bars = sorted(list(self.barcode), key= lambda bar: bar.lifespan(), reverse=True)

        self.color_map_forest = color_map_for_bars(
            ordered_bars,
            seed =seed,
            by_id=False,
            prefer_start=start_color
        )

        return

    def _build_color_map_bars(self):
        """
        Computes a color map which assign a color to each bar in the barcode. 
        Ignores tree structure and cycles through 20 colors from longest to shortest bar 
        Saved as a dictionary {bar: "#RRGGBB"} in self.color_map_bars
        """
        bars_sorted = sorted(list(self.barcode), key = lambda bar:bar.lifespan(), reverse=True )
        colors = sns.color_palette("tab20", len(bars_sorted))

        self.color_map_bars = {bars_sorted[i]: colors[i] for i in range(len(bars_sorted))}
        self.set_longest_bar_colors(coloring = "bars", colors = [   "#1f78b4",   "#e31a1c",  "#33a02c",  "#ff7f00",  "#6a3d9a",  "#e7298a",  "#17becf",   "#bcbd22",   "#b15928",  "#fdb462",  "#7570b3", "#66a61e"]
)
        return

    def _get_color_map(self, coloring: Literal["forest", "bars"] = "forest"):
        """Return the requested bar color map, building it on first use."""
        if coloring == "forest":
            if not hasattr(self, "color_map_forest"):
                self._build_color_map_forest()
            return self.color_map_forest
        elif coloring == "bars":
            if not hasattr(self, "color_map_bars"):
                self._build_color_map_bars()
            return self.color_map_bars
        else:
            raise ValueError("coloring must be 'forest' or 'bars'")

    def set_longest_bar_colors(
        self,
        colors: Sequence[Any],
        coloring: Literal["forest", "bars"] = "forest",
    ) -> None:
        """Overwrite colors for the longest bars in the selected color map."""
        from .color_scheme import _to_hex

        color_map = self._get_color_map(coloring=coloring)
        bars_sorted = sorted(list(self.barcode), key=lambda bar: bar.lifespan(), reverse=True)

        for bar, color in zip(bars_sorted, colors):
            color_map[bar] = _to_hex(color)

        return

    # ----- interior activity plotting -------

    def plot_interior_simplex_activity(
        self,
        ax=None,
        show: bool = True,
        figsize: tuple[float, float] = (5, 5),
        dpi: int = 300,
        coloring: Literal["forest", "bars"] = "forest",
        show_complex: bool = False,
        complex_max_filtration: float | None = None,
        overlap: Literal["longest", "layer"] = "longest",
        vertex_size: float = 2,
        min_activity_length: float = 0.0,
        style: dict[str, Any] | None = None,
        geometry: Literal["cells", "surface"] = "cells",
    ):
        """Plot 2D or 3D interior-simplex activity using Matplotlib.

        Parameters
        ----------
        ax : matplotlib.axes.Axes or None
            Axes to draw on. For a 3D forest, an explicitly supplied axes must
            use ``projection="3d"``.
        show : bool
            If True, call ``matplotlib.pyplot.show`` after plotting.
        figsize : tuple[float, float]
            Figure size used when creating an axes.
        dpi : int
            Figure resolution used when creating an axes.
        coloring : {"forest", "bars"}
            Bar color map to use.
        show_complex : bool
            If True, overlay complex edges.
        complex_max_filtration : float or None
            Maximum filtration value included in the optional complex overlay.
        overlap : {"longest", "layer"}
            Whether a multiply active simplex uses its longest interval or is
            drawn once for every activity interval.
        vertex_size : float
            Point-cloud marker size.
        min_activity_length : float
            Ignore activity intervals shorter than this value.
        style : dict or None
            Renderer-specific style overrides.
        geometry : {"cells", "surface"}
            For 3D only, draw tetrahedral cells or per-bar region boundaries.

        Returns
        -------
        matplotlib.axes.Axes
            Axes containing the activity plot.
        """
        from .interior_activity_plotting import plot_interior_simplex_activity

        return plot_interior_simplex_activity(
            self,
            ax=ax,
            show=show,
            figsize=figsize,
            dpi=dpi,
            coloring=coloring,
            show_complex=show_complex,
            complex_max_filtration=complex_max_filtration,
            overlap=overlap,
            vertex_size=vertex_size,
            min_activity_length=min_activity_length,
            style=style,
            geometry=geometry,
        )

    def plot_interior_simplex_activity_gradient(
        self,
        ax=None,
        show: bool = True,
        figsize: tuple[float, float] = (5, 5),
        dpi: int = 300,
        coloring: Literal["forest", "bars"] = "forest",
        vertex_size: float = 2,
        title: str | None = None,
        min_activity_length: float = 0.0,
        style: dict[str, Any] | None = None,
    ):
        """Plot the smooth 2D interior-activity field.

        This representation is defined only for 2D forests. Parameters are
        forwarded to ``interior_activity_plotting`` without modification.

        Returns
        -------
        matplotlib.axes.Axes
            Axes containing the activity gradient.
        """
        from .interior_activity_plotting import (
            plot_interior_simplex_activity_gradient,
        )

        return plot_interior_simplex_activity_gradient(
            self,
            ax=ax,
            show=show,
            figsize=figsize,
            dpi=dpi,
            coloring=coloring,
            vertex_size=vertex_size,
            title=title,
            min_activity_length=min_activity_length,
            style=style,
        )

    def plot_interior_simplex_activity_plotly(
        self,
        coloring: Literal["forest", "bars"] = "forest",
        show_complex: bool = False,
        complex_max_filtration: float | None = None,
        overlap: Literal["longest", "layer"] = "longest",
        vertex_size: float = 2.0,
        min_activity_length: float = 0.0,
        geometry: Literal["cells", "surface"] = "surface",
        cell_shrink: float = 1.0,
        opacity: float | None = None,
        show: bool = True,
        renderer: str | None = None,
        width: int | None = None,
        height: int | None = None,
        style: dict[str, Any] | None = None,
        edge_mode: Literal["none", "surface", "all"] = "none",
    ):
        """Interactively plot 3D interior activity using Plotly.

        The default clean view draws the boundary of each per-bar activity
        region with no explicit mesh edges. Face opacity scales with activity
        duration over ``(0.35, 0.95)`` by default. Activity meshes are grouped
        by persistence bar for legend toggling and include simplex,
        activity-length and barcode data in hover labels. Plotly is imported
        only when this method is called.

        Parameters
        ----------
        coloring : {"forest", "bars"}
            Bar color map to use.
        show_complex : bool
            If True, overlay a subdued wireframe of the filtered complex.
        complex_max_filtration : float or None
            Maximum filtration value included in the complex wireframe.
        overlap : {"longest", "layer"}
            Whether a multiply active tetrahedron uses its longest interval or
            is included once for every activity interval.
        vertex_size : float
            Plotly point-cloud marker size.
        min_activity_length : float
            Ignore activity intervals shorter than this value.
        geometry : {"surface", "cells"}
            ``"surface"`` cancels shared faces within each bar and is the clean
            presentation default. ``"cells"`` draws every activity
            tetrahedron for structural inspection.
        cell_shrink : float
            Cell-mode shrink factor in ``(0, 1]``. Keep the default ``1`` to
            avoid artificial gaps; smaller values produce an exploded view.
        opacity : float or None
            Optional fixed face opacity. The default ``None`` scales opacity
            linearly with activity duration, relative to the maximum displayed
            duration, through ``style["activity_alpha_range"]``. The default
            range is ``(0.35, 0.95)``.
        show : bool
            If True, display the figure.
        renderer : str or None
            Plotly renderer passed to ``Figure.show``.
        width, height : int or None
            Figure dimensions in pixels.
        style : dict or None
            Plotly style overrides. The most important are
            ``activity_alpha_range``, ``flatshading``, ``lighting``,
            ``lightposition``, ``camera_eye`` and ``remove_axes``.
            ``show_activity_edges`` remains as a compatibility alias; prefer
            ``edge_mode`` in new code.
        edge_mode : {"none", "surface", "all"}
            Activity-edge policy. ``"none"`` is the clean default.
            ``"surface"`` outlines only faces exposed on each per-bar region
            boundary and is the recommended opt-in mode. ``"all"`` outlines
            every tetrahedral cell, including internal and rear-facing edges.
            Surface edges use a darkened bar color unless
            ``style["activity_edge_color"]`` overrides it.

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive 3D figure.
        """
        from .interior_activity_plotly import (
            plot_interior_simplex_activity_plotly,
        )

        return plot_interior_simplex_activity_plotly(
            self,
            coloring=coloring,
            show_complex=show_complex,
            complex_max_filtration=complex_max_filtration,
            overlap=overlap,
            vertex_size=vertex_size,
            min_activity_length=min_activity_length,
            geometry=geometry,
            cell_shrink=cell_shrink,
            opacity=opacity,
            show=show,
            renderer=renderer,
            width=width,
            height=height,
            style=style,
            edge_mode=edge_mode,
        )

    # ----- filtration plotting helpers -------

    def _simplices_present_at_filtration(self, filt_val: float) -> Dict[str, Any]:
        """
        Return simplices present at a filtration value.

        For ambient dimension 2:
            returns edges, triangles
        For ambient dimension 3:
            returns edges, triangles, tetrahedra

        Parameters
        ----------
        filt_val : float
            Filtration threshold.

        Returns
        -------
        dict
            Dictionary containing present simplices.
        """
        if self.dim not in (2, 3):
            raise ValueError("Plotting is only implemented for ambient dimensions 2 and 3.")

        out: Dict[str, Any] = {
            "edges": [],
            "triangles": [],
            "tetrahedra": [],
        }

        for simplex, f in self.filtration:
            if f > filt_val:
                break

            simplex_t = tuple(simplex)

            if self.dim == 2:
                if len(simplex_t) == 2:
                    out["edges"].append(simplex_t)
                elif len(simplex_t) == 3:
                    out["triangles"].append(simplex_t)

            elif self.dim == 3:
                if len(simplex_t) == 2:
                    out["edges"].append(simplex_t)
                elif len(simplex_t) == 3:
                    out["triangles"].append(simplex_t)
                elif len(simplex_t) == 4:
                    out["tetrahedra"].append(simplex_t)

        return out

    def _complex_snapshot_at_filtration(self, filt_val: float) -> Dict[str, Any]:
        """
        Build a backend-agnostic snapshot of the complex and active cycles at
        a given filtration value.

        Parameters
        ----------
        filt_val : float
            Filtration threshold.

        Returns
        -------
        dict
            Snapshot containing points and present simplices.
        """
        pts = np.asarray(self.point_cloud, dtype=float)
        simplices = self._simplices_present_at_filtration(filt_val)

        snapshot: Dict[str, Any] = {
            "dimension": self.dim,
            "filt_val": float(filt_val),
            "points": pts,
        }

        if self.dim == 2:
            snapshot["edges"] = simplices["edges"]
            snapshot["triangles"] = simplices["triangles"]

        elif self.dim == 3:
            tetrahedra = simplices["tetrahedra"]
            standalone_triangles = simplices["triangles"]
            edges = simplices["edges"]

            boundary_from_tets = boundary_faces_from_tetrahedra(
                tetrahedra=tetrahedra,
                point_cloud=pts,
            )
            tet_face_keys = {tuple(sorted(face)) for face in boundary_from_tets}
            standalone_keys = {tuple(sorted(face)) for face in standalone_triangles}

            # Include all boundary faces from tetrahedra, plus triangles not covered by them.
            boundary_faces = list(tet_face_keys | standalone_keys)

            snapshot["triangles"] = boundary_faces
            snapshot["edges"] = edges
            snapshot["tetrahedra"] = tetrahedra
            snapshot["standalone_triangles"] = standalone_triangles

        return snapshot


    # ----- filtration plotting tools -------

    def plot_at_filtration(
        self,
        filt_val: float,
        ax=None,
        signed: bool = False,
        show_cycles: bool = True,
        show: bool = True,
        show_complex: bool = True,
        figsize: tuple[float, float] = (5, 5), 
        vertex_size: float = 7,
        coloring: Literal['forest','bars'] = "forest",
        title: Optional[str] = None,
        min_bar_length: float = 0,
        point_zorder: float = 6,
        cycle_zorder: float = 5,
        dpi: int = 100,
        style_2d: Optional[dict[str, Any]] = None,
        style_3d: Optional[dict[str, Any]] = None,
    ):
        """
        Plot the simplicial filtration at a fixed filtration value.

        Parameters
        ----------
        filt_val : float
            Filtration threshold.
        ax : matplotlib.axes.Axes or None
            Axes to draw on; if None, a new figure+axes are created.
        signed : bool
            Orientation policy for cycle chains in both 2D and 3D:
            - False: cancel opposite-oriented duplicates.
            - True: preserve orientation duplicates.
        show_cycles : bool
            If True, overlay the active cycles at the filtration value.
        show : bool
            If True, calls plt.show() when done.
        show_complex : bool
            Whether to render complex geometry (edges/surfaces).
        figsize : tuple[float, float]
            Figure size used when ``ax`` is None.
        vertex_size : float
            Marker size for point cloud.
        point_zorder : float
            Matplotlib z-order for point markers in 2D plots.
            For example, use ``point_zorder=4, cycle_zorder=6`` to draw
            cycles above points.
        cycle_zorder : float
            Matplotlib z-order for cycle edges in 2D plots.
        coloring : {"forest","bars"}
            Color scheme; builds the map on first use.
        title : str | None
            Title for the axes. Defaults to a filtration summary.
        min_bar_length : float
            Only draw active cycles for bars with lifespan at least this value.
        style_2d : dict | None
            Optional 2D style overrides. Supported keys include:
            ``show_orientation_arrows``,
            ``point_color``, ``point_alpha``, ``complex_face_color``,
            ``complex_face_alpha``, ``complex_edge_color``,
            ``complex_edge_width``, ``complex_edge_alpha``,
            ``cycle_edge_width``,
            ``arrow_linewidth``, ``arrow_scale``.
        style_3d : dict | None
            Optional 3D style overrides. Supported keys include:
            ``camera_eye``, ``remove_axes``,
            ``point_color``, ``point_alpha``, ``depthshade_points``,
            ``complex_color``, ``complex_face_alpha``, ``cycle_face_alpha``,
            ``complex_edge_color``, ``cycle_edge_color``,
            ``complex_edge_width``, ``cycle_edge_width``,
            ``complex_edge_alpha``, ``cycle_edge_alpha``,
            ``antialiased``, ``zsort``, ``desaturate_complex``.
        dpi : int
            DPI used when a new Matplotlib figure is created.

        Returns
        -------
        matplotlib.axes.Axes
        """
        from .simplicial_filtration_plotting import _plot_at_filtration_generic

        return _plot_at_filtration_generic(
            self,
            filt_val=filt_val,
            ax=ax,
            show=show,
            show_complex=show_complex,
            figsize=figsize,
            vertex_size=vertex_size,
            coloring=coloring,
            title=title,
            show_cycles=show_cycles,
            signed=signed,
            min_bar_length=min_bar_length,
            point_zorder=point_zorder,
            cycle_zorder=cycle_zorder,
            dpi=dpi,
            style_2d=style_2d,
            style_3d=style_3d,
        )

    def plot_at_filtration_with_dual(
        self,
        filt_val: float,
        ax=None,
        fill_triangles: bool = True,
        figsize: tuple[float, float] = (7, 7),
        vertex_size: float = 12,
        coloring: Literal['forest','bars'] = "forest",
        dual_vertex_size: float = 12,
        show_cycles: bool = True,
        linewidth_filt: float = 0.6,
        linewidth_cycle: float = 1.8,
        linewidth_dual_edge: float = 0.4,
        show_dual: bool = True,
        show: bool = True,
    ):
        """
        Plot primal and dual edges of the alpha complex at a filtration value.

        Parameters
        ----------
        filt_val : float
            Filtration threshold for displaying simplices.
        ax : matplotlib.axes.Axes or None
            Axes to draw on; a new figure is created if None.
        fill_triangles : bool
            If True, fill triangles that are present at or before filt_val.
        figsize : tuple[float, float]
            Size of the figure if ax is None.
        vertex_size : float
            Marker size for input points.
        coloring : {"forest","bars"}
            Color scheme to use for active cycles.
        dual_vertex_size : float
            Marker size for dual vertices.
        show_cycles : bool
            If True, overlay the active cycles at the filtration value.
        linewidth_filt : float
            Line width for primal edges.
        linewidth_cycle : float
            Line width for cycle edges.
        linewidth_dual_edge : float
            Line width for dual edges.
        show_dual: bool
            If True, overlay the dual edges and dual vertices.  
        show : bool
            If True, calls plt.show() when done.

        Returns
        -------
        matplotlib.axes.Axes
        """
        from .simplicial_filtration_plotting import _plot_at_filtration_with_dual_2d

        return _plot_at_filtration_with_dual_2d(
            self,
            filt_val=filt_val,
            ax=ax,
            fill_triangles=fill_triangles,
            figsize=figsize,
            vertex_size=vertex_size,
            coloring=coloring,
            dual_vertex_size=dual_vertex_size,
            show_cycles=show_cycles,
            linewidth_filt=linewidth_filt,
            linewidth_cycle=linewidth_cycle,
            linewidth_dual_edge=linewidth_dual_edge,
            show_dual=show_dual,
            show=show,
        )

    def plot_barcode_cycle_reps(
        self,
        min_bar_length: float = 0,
        relative_position: float = 0.1,
        ax=None,
        show: bool = True,
        figsize: tuple[float, float] = (7, 7), 
        vertex_size: float = 3,
        point_zorder: float = 3,
        coloring: Literal['forest','bars'] = "forest",
        title: Optional[str] = None,
        show_orientation_arrows: bool = False,
        remove_double_edges: bool = False,
        linewidth_cycle: float = 0.8,
        style_2d: Optional[dict[str, Any]] = None,
    ):
        """
        Plot one representative cycle for each sufficiently long barcode bar.

        The representative for each selected bar is sampled at
        ``birth + lifespan * relative_position``. This method is implemented
        only for 2D point clouds.

        Parameters
        ----------
        min_bar_length : float
            Minimum lifespan of bars to consider.
        relative_position : float
            Relative position in each bar, between 0 and 1.
        ax : matplotlib.axes.Axes or None
            Axes to draw on; if None, a new figure+axes are created.
        show : bool
            If True, calls plt.show() when done.
        figsize : tuple[float, float]
            Figure size used when ``ax`` is None.
        vertex_size : float
            Marker size for point cloud.
        point_zorder : float
            Matplotlib z-order for the point cloud markers.
        coloring : {"forest","bars"}
            Color scheme; builds the map on first use.
        title : str | None
            Title for the axes. Defaults to a relative-position summary.
        show_orientation_arrows : bool
            If True, draw small arrows along each cycle edge to indicate
            the orientation of the cycle representatives.
        remove_double_edges : bool
            If True, cancel edges appearing with opposite orientations before
            plotting.
        linewidth_cycle : float
            Line width for cycle edges.
        style_2d : dict | None
            2D style overrides. Supports the same keys as
            ``plot_at_filtration``. For vertex styling, use
            ``point_color`` and ``point_alpha``. ``cycle_edge_width`` is used
            when supplied; otherwise ``linewidth_cycle`` is kept for backward
            compatibility.

        Returns
        -------
        matplotlib.axes.Axes
        """
        from .simplicial_filtration_plotting import plot_barcode_cycle_reps

        return plot_barcode_cycle_reps(
            self,
            min_bar_length=min_bar_length,
            relative_position=relative_position,
            ax=ax,
            show=show,
            figsize=figsize,
            vertex_size=vertex_size,
            point_zorder=point_zorder,
            coloring=coloring,
            title=title,
            show_orientation_arrows=show_orientation_arrows,
            remove_double_edges=remove_double_edges,
            linewidth_cycle=linewidth_cycle,
            style_2d=style_2d,
        )

    def plot_at_filtration_plotly(
        self,
        filt_val: float,
        coloring: Literal["forest", "bars"] = "forest",
        show_cycles: bool = True,
        fill_triangles: bool = True,
        signed: bool = False,
        min_bar_length: float = 0.0,
        show_complex: bool = True,
        complex_opacity: float = 0.20,
        cycle_opacity: float = 0.55,
        show: bool = True,
        renderer: Optional[str] = None,
        vertex_size: float = 3.0,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ):
        """
        Plot the complex and active cycles at a single filtration value using Plotly.

        Supports ambient dimensions 2 and 3.

        Parameters
        ----------
        filt_val : float
            Filtration threshold.
        coloring : {"forest", "bars"}
            Which color map to use for active bars.
        show_cycles : bool
            If True, overlay cycle representatives.
        fill_triangles : bool
            For 2D only: if True, fill present triangles.
        signed : bool
            If False, cancel opposite-oriented duplicate edges before rendering
            2D cycle representatives or duplicate triangular faces before
            rendering 3D cycle representatives.
        min_bar_length : float
            Only show bars with lifespan >= min_bar_length.
        show_complex : bool
            For 3D only: whether to show the complex boundary mesh.
        complex_opacity : float
            Opacity of the 3D complex mesh.
        cycle_opacity : float
            Opacity of 3D cycle meshes.
        show : bool
            If True, call fig.show().
        renderer : str | None
            Plotly renderer used by ``fig.show()``.
        vertex_size : float
            Plotly marker size for point-cloud vertices.
        width, height : int | None
            Figure dimensions in pixels, forwarded to Plotly layout.

        Returns
        -------
        plotly.graph_objects.Figure
        """
        from .simplicial_filtration_plotly import plot_at_filtration_plotly

        return plot_at_filtration_plotly(
            self,
            filt_val=filt_val,
            coloring=coloring,
            show_cycles=show_cycles,
            fill_triangles=fill_triangles,
            signed=signed,
            min_bar_length=min_bar_length,
            show_complex=show_complex,
            complex_opacity=complex_opacity,
            cycle_opacity=cycle_opacity,
            show=show,
            renderer=renderer,
            vertex_size=vertex_size,
            width=width,
            height=height,
        )

    def plot_filtration_interactive(
        self,
        coloring: Literal["forest", "bars"] = "forest",
        show_cycles: bool = True,
        signed: bool = False,
        filt_max: Optional[float] = None,
        min_bar_length: float = 0.0,
        show_complex: bool = True,
        complex_opacity: float = 0.20,
        cycle_opacity: float = 0.55,
        resolution: int =100,
        show: bool = True,
        renderer: Optional[str] = None,
        fill_triangles: bool = True,
        vertex_size: float = 3.0,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ):
        """
        Create a Plotly slider that moves through filtration values.

        Supports ambient dimensions 2 and 3.

        Parameters
        ----------
        coloring : {"forest", "bars"}
            Which bar color map to use.
        show_cycles : bool
            If True, overlay active cycle representatives.
        signed : bool
            If False, removes simplices which appear with both orientations.
        filt_max : float | None
            Maximum filtration value for the slider. If None, uses
            ``1.03 * max(bar.death for bar in self.barcode)``.
        min_bar_length : float
            Only show bars with lifespan >= min_bar_length.
        show_complex : bool
            For 3D only: whether to show the complex boundary mesh.
        complex_opacity : float
            Opacity of 3D complex mesh.
        cycle_opacity : float
            Opacity of 3D cycle meshes.
        resolution : int
            Number of slider intervals. The figure contains
            ``resolution + 1`` equally spaced frames from 0 to ``filt_max``.
        show : bool
            If True, call fig.show().
        renderer : str | None
            Plotly renderer used by ``fig.show()``.
        fill_triangles : bool
            For 2D only: whether to fill present triangles.
        vertex_size : float
            Plotly marker size for point-cloud vertices.
        width, height : int | None
            Figure dimensions in pixels, forwarded to Plotly layout.

        Returns
        -------
        plotly.graph_objects.Figure
        """
        if self.diff_only_mode:
            raise ValueError(
                "Animations are unavailable with diff_only_mode=True because "
                "reconstructing cycles for every frame can be slow. "
                "Build the forest with diff_only_mode=False to animate it."
            )
        from .simplicial_filtration_plotly import plot_filtration_interactive

        return plot_filtration_interactive(
            self,
            coloring=coloring,
            show_cycles=show_cycles,
            signed=signed,
            filt_max=filt_max,
            min_bar_length=min_bar_length,
            show_complex=show_complex,
            complex_opacity=complex_opacity,
            cycle_opacity=cycle_opacity,
            resolution=resolution,
            show=show,
            renderer=renderer,
            fill_triangles=fill_triangles,
            vertex_size=vertex_size,
            width=width,
            height=height,
        )

    # ------ forest plotting tools ------------

    def plot_persistence_forest(self, **kwargs):
        """Plot persistence trees with barcode colors and a dominant trunk.

        Supports ``min_tree_span``, ``min_bar_length``, ``min_branch_span``,
        ``nodes="none"|"critical"|"all"``, ``collapse_degree2``, ``coloring``,
        ``sort="lifespan"|"birth"|"death"``, ``descending=True|False``,
        ``orientation="vertical"|"horizontal"``,
        ``edge_style="curved"|"straight"|"routed"``, ``curvature``,
        ``branch_angle``, ``min_clearance``, ``node_size``, ``node_alpha``,
        and Matplotlib styling. Filters affect only the display. See
        :func:`persforest.forest_plotting._plot_persistence_forest_generic`
        for full parameter descriptions and optional layout metadata.
        """
        from .forest_plotting import _plot_persistence_forest_generic
        return _plot_persistence_forest_generic(self, **kwargs)

    def plot_barcode(self, *args, **kwargs):
        """
        Plot a 1D barcode from self.barcode (a set[Bar]).

        Intervals run from birth to death, horizontally by default. Use
        orientation="vertical" to share a filtration axis with a forest plot.
        Infinite intervals end in an arrow.

        Parameters
        ----------
        ax : matplotlib.axes.Axes | None
            If given, draw on this axes. Otherwise a new figure/axes is created.
        sort : {"length","birth","death",None}
            Sort bars before plotting (None preserves current order).
            Default is "birth".
        title : str | None
            Plot title. Defaults to "$H_d$ Barcode", where d is the ambient
            dimension of the point cloud minus one.
        orientation : {"horizontal", "vertical"}
            Direction of barcode intervals (default: horizontal).
        xlabel : str
            Filtration-axis label, also used vertically unless ylabel is given.
        ylabel : str or None
            Override the filtration-axis label for vertical barcodes.
        coloring : {"forest","bars","none","grey"}
            Which color scheme to use:
            - "forest": use self.color_map_forest (tree-structured colors).
            - "bars":   use self.color_map_bars (ignores tree structure).
            - "none":   use Matplotlib defaults.
            - "grey":   draw all bars in black.
            If the chosen color map does not exist yet, it is built as in
            `plot_at_filtration`.
        max_bars : int
            If > 0, display at most this many bars, keeping the longest ones
            (by lifespan). 0 means show all bars.
        min_bar_length : float
            Filter out bars with lifespan < min_bar_length before plotting.
        bar_width : float
            Line width used to draw each barcode interval.
        descending : bool
            If True, reverse the selected sort order.
        tight_layout : bool
            If True, call ``fig.tight_layout()`` after drawing.

        Returns
        -------
        ax : matplotlib.axes.Axes
            The axes the barcode was drawn on.
        """
        from .forest_plotting import _plot_barcode_generic

        return _plot_barcode_generic(self, *args,**kwargs)

    # --------- animation -------------

    def animate_filtration(
        self,
        filename: Optional[str] = None,
        format: Optional[Literal["mp4", "html"]] = None,
        with_barcode: bool = False,
        fps: int = 20,
        frames: int = 200,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
        coloring: Literal["forest", "bars"] = "forest",
        signed: bool = False,
        show_cycles: bool = True,
        show_complex: bool = True,
        dpi: int = 200,
        figsize: Optional[tuple[float, float]] = None,
        pixel_size: Optional[tuple[int, int]] = None,
        panel_width_ratios: tuple[float, float] = (1.0, 1.0),
        panel_spacing: float = 0.08,
        figure_margins: Optional[dict[str, float]] = None,
        filtration_kwargs: Optional[dict] = None,
        barcode_kwargs: Optional[dict] = None,
        camera_mode: Literal["fixed", "orbit"] = "fixed",
        # Deprecated aliases (kept for backward compatibility)
        cloud_figsize: Optional[tuple[float, float]] = None,
        total_figsize: Optional[tuple[float, float]] = None,
        plot_kwargs: Optional[dict] = None,
        alpha_digits: Optional[int] = None,
        radius_box_corner: Literal["upper right", "upper left", "lower right", "lower left"] = "upper right",
    ):
        """
        Animate the filtration with automatic 2D/3D backend dispatch.

        Dispatch rules:
        - 2D: uses the existing matplotlib animation pipeline.
        - 3D + MP4: uses a matplotlib frame renderer and ffmpeg assembly.
        - 3D + HTML: uses the existing Plotly interactive pipeline.

        Parameters
        ----------
        filename : str | None
            Output path. If omitted, a default filename is chosen for exports.
        format : {"mp4", "html"} | None
            Output format. If None, inferred from ``filename``; defaults to
            ``"mp4"`` when not inferable.
        with_barcode : bool
            If True, show a barcode panel with a moving filtration marker.
        fps : int
            Frames per second for MP4 output.
        frames : int
            Number of sampled filtration values.
        t_min, t_max : float | None
            Optional filtration interval.
        coloring : {"forest", "bars"}
            Color map used for cycle overlays and barcode.
        signed : bool
            If False, cancel opposite-oriented duplicate simplices first.
        show_cycles : bool
            Whether to display active cycle representatives.
        show_complex : bool
            Whether to render complex geometry.
        dpi : int
            DPI used for matplotlib frame rendering and video export.
        figsize : tuple[float, float] | None
            Matplotlib figure size in inches.
            Defaults to (6, 6) without barcode and (10, 5) with barcode.
        pixel_size : tuple[int, int] | None
            Figure size in pixels. If provided, overrides ``figsize``.
        panel_width_ratios : tuple[float, float]
            Relative widths of cloud/barcode panels when ``with_barcode=True``.
        panel_spacing : float
            Horizontal spacing between cloud and barcode panels.
        figure_margins : dict[str, float] | None
            Outer figure margins with keys ``left``, ``right``, ``bottom``,
            and ``top`` passed to ``subplots_adjust``.
        filtration_kwargs : dict | None
            Extra kwargs forwarded to ``plot_at_filtration`` (except ``ax``,
            ``show`` and ``filt_val``). For rendering controls, use top-level
            ``show_cycles``/``show_complex``; keep this dict for values like
            ``vertex_size`` and 3D style values such as
            ``style_3d={'camera_eye': ..., 'complex_face_alpha': ..., 'cycle_face_alpha': ...}``.
            Backward-compatible keys are translated before forwarding:
            ``fill_triangles`` to ``show_complex``, ``remove_double_edges`` to
            ``signed``, ``linewidth_filt`` and ``linewidth_cycle`` to 2D style
            widths, ``show_orientation_arrows`` to 2D style, and
            ``camera_eye``/``remove_axes`` to 3D style.
        barcode_kwargs : dict | None
            Extra kwargs forwarded to barcode plotting for matplotlib paths.
            For animations with a barcode panel, the generic helper manages
            ``ax`` and uses the top-level ``coloring`` for both panels.
        camera_mode : {"fixed", "orbit"}
            3D camera mode.
        cloud_figsize, total_figsize : tuple[float, float] | None
            Deprecated aliases for ``figsize``. ``total_figsize`` applies when
            ``with_barcode=True``; ``cloud_figsize`` applies otherwise.
        plot_kwargs : dict | None
            Deprecated alias for ``filtration_kwargs``.
        radius_box_corner : {"upper right", "upper left", "lower right", "lower left"}
            Radius label corner for Matplotlib animations (default: "upper right").
            Uses an 8 pt inset. Does not affect the interactive 3D HTML output.
        alpha_digits : int | None
            Number of digits shown in the filtration value overlay (matplotlib paths).

        Returns
        -------
        object
            - 2D path: ``(anim, fig)`` from matplotlib.
            - 3D MP4 path: output filename string.
            - 3D HTML path: Plotly figure.
        """
        if self.diff_only_mode:
            raise ValueError(
                "Animations are unavailable with diff_only_mode=True because "
                "reconstructing cycles for every frame can be slow. "
                "Build the forest with diff_only_mode=False to animate it."
            )
        from pathlib import Path
        from .simplicial_filtration_animation import (
            _animate_filtration_generic, _validate_radius_box_corner,
        )

        _validate_radius_box_corner(radius_box_corner)

        out_format = format
        if out_format is None and filename is not None:
            suffix = Path(filename).suffix.lower()
            if suffix in {".mp4", ".html"}:
                out_format = suffix[1:]
        if out_format is None:
            out_format = "mp4"
        if out_format not in {"mp4", "html"}:
            raise ValueError(f"Unsupported animation format: {out_format!r}. Use 'mp4' or 'html'.")

        if plot_kwargs is not None:
            warnings.warn(
                "`plot_kwargs` is deprecated; use `filtration_kwargs`.",
                DeprecationWarning,
                stacklevel=2,
            )
            if filtration_kwargs is None:
                filtration_kwargs = dict(plot_kwargs)
            else:
                merged = dict(plot_kwargs)
                merged.update(filtration_kwargs)
                filtration_kwargs = merged

        if cloud_figsize is not None or total_figsize is not None:
            warnings.warn(
                "`cloud_figsize` and `total_figsize` are deprecated; use `figsize=(w, h)`.",
                DeprecationWarning,
                stacklevel=2,
            )
            if figsize is None:
                if with_barcode and total_figsize is not None:
                    figsize = total_figsize
                elif (not with_barcode) and cloud_figsize is not None:
                    figsize = cloud_figsize

        base_filtration_kwargs: dict[str, Any] = {}
        if filtration_kwargs is not None:
            base_filtration_kwargs.update(filtration_kwargs)
    
        style_2d = dict(base_filtration_kwargs.pop("style_2d", {}) or {})
        style_3d = dict(base_filtration_kwargs.pop("style_3d", {}) or {})

        if "fill_triangles" in base_filtration_kwargs:
            base_filtration_kwargs.setdefault(
                "show_complex",
                bool(base_filtration_kwargs.pop("fill_triangles")),
            )

        if "remove_double_edges" in base_filtration_kwargs:
            base_filtration_kwargs.setdefault(
                "signed",
                not bool(base_filtration_kwargs.pop("remove_double_edges")),
            )

        if "linewidth_filt" in base_filtration_kwargs:
            style_2d.setdefault(
                "complex_edge_width",
                float(base_filtration_kwargs.pop("linewidth_filt")),
            )
        if "linewidth_cycle" in base_filtration_kwargs:
            style_2d.setdefault(
                "cycle_edge_width",
                float(base_filtration_kwargs.pop("linewidth_cycle")),
            )

        if "show_orientation_arrows" in base_filtration_kwargs:
            style_2d.setdefault(
                "show_orientation_arrows",
                bool(base_filtration_kwargs.pop("show_orientation_arrows")),
            )

        if "camera_eye" in base_filtration_kwargs:
            style_3d.setdefault("camera_eye", base_filtration_kwargs.pop("camera_eye"))
        if "remove_axes" in base_filtration_kwargs:
            style_3d.setdefault(
                "remove_axes",
                bool(base_filtration_kwargs.pop("remove_axes")),
            )

        base_filtration_kwargs["signed"] = bool(signed)
        base_filtration_kwargs["show_cycles"] = bool(show_cycles)
        base_filtration_kwargs["show_complex"] = bool(show_complex)

        if style_2d:
            base_filtration_kwargs["style_2d"] = style_2d
        if style_3d:
            base_filtration_kwargs["style_3d"] = style_3d

        if self.dim == 2:
            if out_format == "html":
                raise ValueError("HTML animation export is only implemented for ambient dimension 3.")

            resolved_filename = filename
            if resolved_filename is not None and Path(resolved_filename).suffix.lower() == "":
                resolved_filename = f"{resolved_filename}.mp4"

            filtration_panel_kwargs = dict(base_filtration_kwargs)
            barcode_panel_kwargs = {}
            if barcode_kwargs is not None:
                barcode_panel_kwargs.update(barcode_kwargs)
            t_max_2d = t_max
            if t_max_2d is None:
                finite_deaths = [float(bar.death) for bar in self.barcode if np.isfinite(float(bar.death))]
                if finite_deaths:
                    t_max_2d = max(finite_deaths)
                else:
                    finite_filtration = [float(f) for _, f in self.filtration if np.isfinite(float(f))]
                    if finite_filtration:
                        t_max_2d = max(finite_filtration)

            return _animate_filtration_generic(
                self,
                filename=resolved_filename,
                fps=fps,
                frames=frames,
                coloring=coloring,
                with_barcode=with_barcode,
                t_min=t_min,
                t_max=t_max_2d,
                dpi=dpi,
                figsize=figsize,
                pixel_size=pixel_size,
                panel_width_ratios=panel_width_ratios,
                panel_spacing=panel_spacing,
                figure_margins=figure_margins,
                filtration_kwargs=filtration_panel_kwargs,
                barcode_kwargs=barcode_panel_kwargs,
                alpha_digits=alpha_digits,
                radius_box_corner=radius_box_corner,
            )

        if self.dim == 3:
            if out_format == "html":
                html_width = None
                html_height = None
                if pixel_size is not None:
                    if len(pixel_size) != 2:
                        raise ValueError("pixel_size must be a 2-tuple (width, height).")
                    html_width = int(pixel_size[0])
                    html_height = int(pixel_size[1])
                elif figsize is not None:
                    html_width = int(round(float(figsize[0]) * float(dpi)))
                    html_height = int(round(float(figsize[1]) * float(dpi)))

                filtration_panel_kwargs = dict(base_filtration_kwargs)
                style_3d = dict(filtration_panel_kwargs.get("style_3d", {}) or {})

                fig = self.plot_filtration_interactive(
                    coloring=coloring,
                    show_cycles=filtration_panel_kwargs.get("show_cycles", True),
                    signed=filtration_panel_kwargs["signed"],
                    filt_max=t_max,
                    show_complex=filtration_panel_kwargs.get("show_complex", True),
                    complex_opacity=float(style_3d.get("complex_face_alpha", 0.20)),
                    cycle_opacity=float(style_3d.get("cycle_face_alpha", 0.55)),
                    resolution=frames,
                    show=False,
                    vertex_size=float(filtration_panel_kwargs.get("vertex_size", 3.0)),
                    width=html_width,
                    height=html_height,
                )
                resolved_filename = filename if filename is not None else "filtration_animation_3d.html"
                if Path(resolved_filename).suffix.lower() == "":
                    resolved_filename = f"{resolved_filename}.html"
                fig.write_html(str(resolved_filename))
                return fig

            resolved_filename = filename if filename is not None else "filtration_animation_3d.mp4"
            if Path(resolved_filename).suffix.lower() == "":
                resolved_filename = f"{resolved_filename}.mp4"

            filtration_panel_kwargs = {"camera_mode": camera_mode, **base_filtration_kwargs}

            barcode_panel_kwargs = {}
            if barcode_kwargs is not None:
                barcode_panel_kwargs.update(barcode_kwargs)

            t_max_3d = t_max
            if t_max_3d is None:
                finite_deaths = [float(bar.death) for bar in self.barcode if np.isfinite(float(bar.death))]
                if finite_deaths:
                    t_max_3d = max(finite_deaths)
                else:
                    finite_filtration = [float(f) for _, f in self.filtration if np.isfinite(float(f))]
                    if finite_filtration:
                        t_max_3d = max(finite_filtration)

            return _animate_filtration_generic(
                self,
                filename=resolved_filename,
                with_barcode=with_barcode,
                fps=fps,
                frames=frames,
                t_min=t_min,
                t_max=t_max_3d,
                coloring=coloring,
                dpi=dpi,
                figsize=figsize,
                pixel_size=pixel_size,
                panel_width_ratios=panel_width_ratios,
                panel_spacing=panel_spacing,
                figure_margins=figure_margins,
                filtration_kwargs=filtration_panel_kwargs,
                barcode_kwargs=barcode_panel_kwargs,
                alpha_digits=alpha_digits,
                radius_box_corner=radius_box_corner,
            )

        raise ValueError("animate_filtration is only implemented for ambient dimensions 2 and 3.")

    def animate_barcode_measurement(
                self,
                cycle_func,
                signed: bool = True,
                bar = None,
                *args,
                **kwargs,
        ):
        """
        Animate the filtration together with a barcode measurement.

        This is the animated analogue of :meth:`plot_barcode_measurement`.
        The left panel shows :meth:`plot_at_filtration` at a moving
        filtration value, while the right panel shows the associated
        barcode measurement with a vertical line indicating the current
        filtration value.

        Parameters
        ----------
        cycle_func :
            Callable ``(chain, point_cloud) -> float`` that assigns a scalar
            to each cycle representative associated to the chosen bar.
            See :meth:`plot_barcode_measurement` for details.
        signed : bool, optional
            If ``True`` (default), ``cycle_func`` is called on the signed
            cycle representatives. If ``False``, the chains are first
            passed through ``chain.unsigned()``.
        bar :
            Bar to use for the measurement. If ``None``, the method uses
            ``self.max_bar()`` inside the generic helper.
        *args, **kwargs :
            Forwarded to
            :func:`forest_landscapes.animate_barcode_measurement_generic`.
            Typical keyword arguments include ``filename``, ``fps``,
            ``frames``, ``t_min``, ``t_max``, ``dpi``, ``total_figsize``,
            ``filtration_kwargs`` and ``measurement_kwargs``.
            ``filtration_kwargs`` is copied and normalized before forwarding:
            ``fill_triangles``, ``remove_double_edges``, ``linewidth_filt``,
            ``linewidth_cycle``, ``show_orientation_arrows``, ``camera_eye``
            and ``remove_axes`` are translated to the current
            ``plot_at_filtration`` style keys. ``plot_kwargs`` is no longer
            accepted.

        Returns
        -------
        anim, fig :
            A pair ``(anim, fig)`` where ``anim`` is a
            :class:`matplotlib.animation.FuncAnimation` and ``fig`` is the
            underlying figure.
        """
        if self.diff_only_mode:
            raise ValueError(
                "Animations are unavailable with diff_only_mode=True because "
                "reconstructing cycles for every frame can be slow. "
                "Build the forest with diff_only_mode=False to animate it."
            )
        from .forest_landscapes import animate_barcode_measurement_generic
        from copy import deepcopy

        kwargs = dict(kwargs)
        if "plot_kwargs" in kwargs:
            raise TypeError(
                "`plot_kwargs` is no longer supported; use `filtration_kwargs`."
            )
        raw_filtration_kwargs = kwargs.get("filtration_kwargs", None)
        if raw_filtration_kwargs is not None:
            if not isinstance(raw_filtration_kwargs, dict):
                raise TypeError("filtration_kwargs must be a dict when provided.")
            filtration_kwargs = deepcopy(raw_filtration_kwargs)
        else:
            filtration_kwargs = {}

        style_2d = dict(filtration_kwargs.pop("style_2d", {}) or {})
        style_3d = dict(filtration_kwargs.pop("style_3d", {}) or {})

        if "fill_triangles" in filtration_kwargs:
            filtration_kwargs["show_complex"] = bool(filtration_kwargs.pop("fill_triangles"))

        if "remove_double_edges" in filtration_kwargs:
            filtration_kwargs["signed"] = not bool(filtration_kwargs.pop("remove_double_edges"))

        if "linewidth_filt" in filtration_kwargs:
            style_2d["complex_edge_width"] = float(filtration_kwargs.pop("linewidth_filt"))
        if "linewidth_cycle" in filtration_kwargs:
            style_2d["cycle_edge_width"] = float(filtration_kwargs.pop("linewidth_cycle"))

        if "show_orientation_arrows" in filtration_kwargs:
            style_2d["show_orientation_arrows"] = bool(
                filtration_kwargs.pop("show_orientation_arrows")
            )

        if "camera_eye" in filtration_kwargs:
            style_3d["camera_eye"] = filtration_kwargs.pop("camera_eye")
        if "remove_axes" in filtration_kwargs:
            style_3d["remove_axes"] = bool(filtration_kwargs.pop("remove_axes"))

        # `alpha_digits` is not a `plot_at_filtration` kwarg in this animation path.
        filtration_kwargs.pop("alpha_digits", None)

        if style_2d:
            filtration_kwargs["style_2d"] = style_2d
        if style_3d:
            filtration_kwargs["style_3d"] = style_3d

        kwargs["filtration_kwargs"] = filtration_kwargs

        if signed:
            def _cycle_value(chain, point_cloud):
                # `chain` is a SignedChain
                return float(cycle_func(chain, point_cloud))
        else:
            def _cycle_value(chain, point_cloud):
                # `chain` is a SignedChain
                return float(cycle_func(chain.unsigned(), point_cloud))

        return animate_barcode_measurement_generic(
            forest=self,
            cycle_func=_cycle_value,
            bar=bar,
            *args,
            **kwargs,
        )

    #------- measurement landscape ----------------

    def plot_barcode_measurement(
        self,
        cycle_func,
        signed: bool = False,
        bar = None,
        ax=None,
        x_range: Optional[Tuple[float, float]] = None,
        y_range: Optional[Tuple[float, float]] = None,
        title: Optional[str] = None,
        label: Optional[str] = None,
        show_baseline: bool = True,
        show: bool = False,
        *args,
        **kwargs,
    ):
        """
        Plot a scalar measurement of cycles along each bar.

        Parameters
        ----------
        cycle_func : callable
            Function returning a scalar for a SignedChain and point cloud.
        signed : bool
            If True, evaluate ``cycle_func`` on the stored signed chain. If
            False, evaluate it after cancelling opposing simplices.
        bar : PFBar | None
            If provided, restrict the plot to a single bar.
        ax : matplotlib.axes.Axes | None
            Axes to draw on; if None, a new figure is created.
        x_range, y_range : (float, float) | None
            Manual axis limits for the step plot.
        title : str | None
            Custom plot title.
        label : str | None
            Legend label for the curve.
        show_baseline : bool
            If True, draw the baseline of the step function.
        show : bool
            If True, call ``plt.show()`` after plotting.
        *args :
            Forwarded to ``forest_landscapes.plot_barcode_measurement_generic``.
        **kwargs :
            Forwarded to ``StepFunctionData.plot`` (e.g., ``baseline_kwargs``,
            line color/linewidth, etc.).

        Returns
        -------
        tuple[matplotlib.axes.Axes, StepFunctionData]
            The axes and the piecewise-constant measurement data.
        """
        from .forest_landscapes import plot_barcode_measurement_generic

        if signed:
            def _cycle_func(chain, point_cloud):
                return float(cycle_func(chain, point_cloud))
        else:
            def _cycle_func(chain, point_cloud):
                return float(cycle_func(chain.unsigned(), point_cloud))

        return plot_barcode_measurement_generic(
            forest=self,
            cycle_func=_cycle_func,
            bar=bar,
            ax=ax,
            x_range=x_range,
            y_range=y_range,
            title=title,
            label=label,
            show_baseline=show_baseline,
            show=show,
            *args,
            **kwargs,
        )

    def compute_measurement_landscapes(
        self,
        cycle_func,
        label: str,
        *,
        max_k: int = 5,
        num_grid_points: int = 512,
        min_bar_length: float = 0.0,
        x_grid: Optional[NDArray[np.float64]] = None,
        cache: bool = True,
        signed: bool = False,
        cache_functionals: bool = False,
        functionals_label: Optional[str] = None,
        compute_functionals: bool = True,
    ):
        """
        Compute measurement landscapes for this PersistenceForest.

        Parameters
        ----------
        cycle_func : callable
            A function

                cycle_func(chain, point_cloud) -> float

            where ``chain`` is a SignedChain. Measurements must be finite and
            nonnegative; negative, NaN, and infinite results raise
            ``ValueError``. Examples include total length and mass.
        label : str
            Key used to store the family in ``self.landscape_families`` when
            ``cache=True``.
        max_k : int
            Number of landscape levels λ_1..λ_max_k.
        num_grid_points : int, optional
            Number of x-grid samples (if x_grid is None).
        min_bar_length : float, optional
            Ignore bars with lifespan < min_bar_length.
        x_grid : np.ndarray | None, optional
            Optional common grid to evaluate all landscapes on.
        cache : bool
            If True, store the resulting family in ``self.landscape_families``
            under ``label``.
        signed : bool
            If True, evaluate ``cycle_func`` on stored signed chains. If False,
            evaluate it after cancelling opposing simplices.
        cache_functionals : bool
            If True, store the per-bar ``BarcodeFunctionals`` in
            ``self.barcode_functionals``.
        functionals_label : str | None
            Label used when caching or retrieving per-bar functionals. If None,
            the generic helper uses ``label``.
        compute_functionals : bool
            If True, compute per-bar functionals before building landscapes. If
            False, reuse cached functionals with ``functionals_label``.

        Returns
        -------
        MeasurementLandscapeFamily
            Family of landscapes evaluated for each bar.

        Raises
        ------
        RuntimeError
            If the barcode has not been computed yet.
        """

        if not self._barcode_computed:
            raise RuntimeError("Barcode has not been computed; call compute_barcode() first")
        if signed:
            def _cycle_value(chain, point_cloud):
                # `chain` is a SignedChain
                return float(cycle_func(chain, point_cloud))
        else:
            def _cycle_value(chain, point_cloud):
                # `chain` is a SignedChain
                return float(cycle_func(chain.unsigned(), point_cloud))
    
        from .forest_landscapes import compute_measurement_landscape_family

        return compute_measurement_landscape_family(
            self,
            _cycle_value,
            max_k=max_k,
            num_grid_points=num_grid_points,
            mode='pyramid',
            label=label,
            min_bar_length=min_bar_length,
            x_grid=x_grid,
            cache = cache,
            cache_functionals=cache_functionals,
            functionals_label=functionals_label,
            compute_functionals=compute_functionals,
        )

    def compute_generalized_landscape_family(
        self,
        cycle_func,
        label: str,
        *,
        max_k: int = 5,
        num_grid_points: int = 512,
        min_bar_length: float = 0.0,
        x_grid: Optional[NDArray[np.float64]] = None,
        cache: bool = True,
        signed: bool = False,
        cache_functionals: bool = False,
        functionals_label: Optional[str] = None,
        compute_functionals: bool = True,
    ):
        """Legacy compatibility wrapper for compute_measurement_landscapes."""
        return self.compute_measurement_landscapes(
            cycle_func=cycle_func,
            label=label,
            max_k=max_k,
            num_grid_points=num_grid_points,
            min_bar_length=min_bar_length,
            x_grid=x_grid,
            cache=cache,
            signed=signed,
            cache_functionals=cache_functionals,
            functionals_label=functionals_label,
            compute_functionals=compute_functionals,
        )

    def plot_measurement_landscapes(
        self,
        label: str,
        ks: Optional[list[int]] = None,
        ax=None,
        title: Optional[str] = None,
        *args,
        show_legend: Optional[bool] = None,
        linewidth: Optional[float] = None,
        cmap: Optional[Union[str, Colormap]] = None,
        higher_layers_on_top: bool = False,
        **kwargs,
    ):
        """
        Plot previously computed measurement landscapes.

        Parameters
        ----------
        label : str
            Identifier used when the family was computed.
        ks : list[int] | None
            Which landscape levels to plot. Defaults to all available.
        ax : matplotlib.axes.Axes | None
            Axes to draw on; if None, a new figure is created.
        title : str | None
            Custom plot title.
        show : bool
            Forwarded through ``**kwargs`` to the generic plotting helper; if
            True, call ``plt.show()`` after plotting.
        show_legend : bool | None
            Whether to show the legend. Defaults to showing it for fewer than
            10 plotted landscapes and hiding it otherwise.
        linewidth : float | None
            Line width for the landscape plots. If omitted, Matplotlib's
            default line width is used.
        cmap : str or matplotlib.colors.Colormap | None
            Sequential colormap used across the selected landscape levels.
            Colors follow increasing ``k``.
            Named reversed colormaps such as ``"viridis_r"`` are supported.
            If omitted, Matplotlib's default color cycle is used.
        higher_layers_on_top : bool
            If True, landscape levels with larger ``k`` are drawn in front of
            levels with smaller ``k``. The default keeps lower levels,
            including the first landscape, in front.

        Returns
        -------
        matplotlib.axes.Axes
            Axes containing the landscape plot.
        """
        from .forest_landscapes import plot_landscape_family
        return plot_landscape_family(
            self,
            label,
            ks,
            ax,
            title,
            *args,
            show_legend=show_legend,
            linewidth=linewidth,
            cmap=cmap,
            higher_layers_on_top=higher_layers_on_top,
            **kwargs,
        )

    def plot_landscape_family(
        self,
        label: str,
        ks: Optional[list[int]] = None,
        ax=None,
        title: Optional[str] = None,
        *args,
        show_legend: Optional[bool] = None,
        linewidth: Optional[float] = None,
        cmap: Optional[Union[str, Colormap]] = None,
        higher_layers_on_top: bool = False,
        **kwargs,
    ):
        """Legacy compatibility wrapper for plot_measurement_landscapes."""
        return self.plot_measurement_landscapes(
            label,
            ks,
            ax,
            title,
            *args,
            show_legend=show_legend,
            linewidth=linewidth,
            cmap=cmap,
            higher_layers_on_top=higher_layers_on_top,
            **kwargs,
        )

    def plot_landscape_comparison_between_functionals(
        self,
        labels: list[str],
        k: int = 1,
        ax=None,
        title: Optional[str] = None,
        *args, 
        **kwargs
    ):
        """
        Compare multiple measurement landscape families on the same axes.

        Parameters
        ----------
        labels : list[str]
            Labels of the landscape families to compare.
        k : int
            Which landscape level to compare.
        ax : matplotlib.axes.Axes | None
            Axes to draw on; if None, a new figure is created.
        title : str | None
            Custom plot title.

        Returns
        -------
        matplotlib.axes.Axes
            Axes containing the comparison plot.
        """
        from .forest_landscapes import plot_landscape_comparison_between_functionals
        return plot_landscape_comparison_between_functionals(self, labels=labels, k=k, ax=ax, title=title, *args, **kwargs)
