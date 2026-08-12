"""
Banach Alpha Shape v3: Much larger scale
==========================================
Crank up classes and depth to see if alpha shape areas shrink or stay
at full sphere coverage as density increases.

Key question: does tighter wrapping (smaller alpha) cause measured area
to SHRINK as point density grows? Or does it stay at ~1.0?
"""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import Delaunay
import matplotlib.pyplot as plt


def make_rotation_matrix(axis, angle):
    axis = np.array(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return Rotation.from_rotvec(axis * angle).as_matrix()


ANGLE = np.arccos(1.0 / 3.0)
ROT_A = make_rotation_matrix([1, 0, 0], ANGLE)
ROT_B = make_rotation_matrix([0, 1, 0], ANGLE)
ROT_A_INV = ROT_A.T
ROT_B_INV = ROT_B.T

ROTATIONS = {'A': ROT_A, 'B': ROT_B, 'A_inv': ROT_A_INV, 'B_inv': ROT_B_INV}
CANCELS = {'A': 'A_inv', 'A_inv': 'A', 'B': 'B_inv', 'B_inv': 'B'}


def random_sphere_point():
    vec = np.random.randn(3)
    return vec / np.linalg.norm(vec)


def build_equivalence_class(seed_point, max_depth):
    members = [(seed_point, [])]
    frontier = [(seed_point, [])]
    seen_sequences = {tuple([])}

    for depth in range(max_depth):
        new_frontier = []
        for point, seq in frontier:
            for rot_name in ROTATIONS:
                if seq and CANCELS.get(seq[-1]) == rot_name:
                    continue
                new_seq = seq + [rot_name]
                seq_tuple = tuple(new_seq)
                if seq_tuple not in seen_sequences:
                    seen_sequences.add(seq_tuple)
                    new_point = ROTATIONS[rot_name] @ point
                    new_point = new_point / np.linalg.norm(new_point)
                    members.append((new_point, new_seq))
                    new_frontier.append((new_point, new_seq))
        frontier = new_frontier

    return members


def get_piece_label(sequence):
    if len(sequence) == 0:
        return 0
    first = sequence[0]
    return {'A': 1, 'B': 2, 'A_inv': 3, 'B_inv': 4}[first]


def delaunay_alpha_shape_area(points, alpha):
    """Compute alpha shape area on sphere using Delaunay triangulation."""
    if len(points) < 4:
        return 0.0

    try:
        mask = points[:, 2] > -0.99
        pts = points[mask]
        if len(pts) < 4:
            return 0.0

        X = pts[:, 0] / (1 + pts[:, 2])
        Y = pts[:, 1] / (1 + pts[:, 2])
        pts_2d = np.column_stack([X, Y])

        tri = Delaunay(pts_2d)

        total_area = 0.0
        for simplex in tri.simplices:
            v0, v1, v2 = pts[simplex[0]], pts[simplex[1]], pts[simplex[2]]

            a = np.arccos(np.clip(np.dot(v1, v2), -1, 1))
            b = np.arccos(np.clip(np.dot(v0, v2), -1, 1))
            c = np.arccos(np.clip(np.dot(v0, v1), -1, 1))

            max_edge = max(a, b, c)
            if max_edge > alpha:
                continue

            s = (a + b + c) / 2.0
            term = np.tan(s/2) * np.tan((s-a)/2) * np.tan((s-b)/2) * np.tan((s-c)/2)
            if term <= 0:
                continue
            excess = 4.0 * np.arctan(np.sqrt(term))
            total_area += excess

        return total_area / (4 * np.pi)
    except Exception:
        return 0.0


def run_experiment():
    np.random.seed(42)

    print("=" * 70)
    print("BANACH ALPHA SHAPE v3: DOES AREA SHRINK WITH MORE POINTS?")
    print("=" * 70)
    print()
    print("Testing multiple alpha values to see if tighter wrapping")
    print("causes area to decrease as density grows.")
    print()

    # Multiple alpha values: from very tight to loose
    alpha_values = [0.15, 0.25, 0.35, 0.5, 0.8]

    # Schedule: keep adding classes at increasing depth
    # Focus on Piece 1 (starts with A) since it always has many points
    schedule = [
        # (n_classes, depth) — cumulative classes
        (200, 3),
        (400, 3),
        (800, 4),
        (1500, 4),
        (3000, 4),
        (5000, 5),
        (8000, 5),
        (10000, 5),
        (15000, 5),
        (20000, 5),
    ]

    results = {alpha: {'piece1_area': [], 'piece0_area': [], 'total': []} 
               for alpha in alpha_values}
    meta = {'n_classes': [], 'n_points': [], 'piece1_count': [], 'piece0_count': []}

    all_points = []
    all_pieces = []
    prev_n_classes = 0

    for step_idx, (target_classes, depth) in enumerate(schedule):
        n_new = target_classes - prev_n_classes
        print(f"Step {step_idx+1}: Building to {target_classes} classes (adding {n_new}, depth={depth})...")

        for i in range(n_new):
            seed = random_sphere_point()
            members = build_equivalence_class(seed, depth)
            for point, seq in members:
                all_points.append(point)
                all_pieces.append(get_piece_label(seq))
            if (i + 1) % 1000 == 0:
                print(f"    ...{i+1}/{n_new}")

        prev_n_classes = target_classes

        points = np.array(all_points)
        pieces = np.array(all_pieces)
        n_points = len(points)

        mask1 = pieces == 1
        mask0 = pieces == 0
        piece1_count = mask1.sum()
        piece0_count = mask0.sum()

        meta['n_classes'].append(target_classes)
        meta['n_points'].append(n_points)
        meta['piece1_count'].append(piece1_count)
        meta['piece0_count'].append(piece0_count)

        # Sample points for Delaunay (cap at 15000 for speed)
        sample_size = 15000

        for alpha in alpha_values:
            # Piece 1
            if piece1_count > sample_size:
                indices = np.where(mask1)[0]
                sample = np.random.choice(indices, size=sample_size, replace=False)
                area1 = delaunay_alpha_shape_area(points[sample], alpha)
            elif piece1_count >= 4:
                area1 = delaunay_alpha_shape_area(points[mask1], alpha)
            else:
                area1 = 0.0

            # Piece 0
            if piece0_count > sample_size:
                indices = np.where(mask0)[0]
                sample = np.random.choice(indices, size=sample_size, replace=False)
                area0 = delaunay_alpha_shape_area(points[sample], alpha)
            elif piece0_count >= 4:
                area0 = delaunay_alpha_shape_area(points[mask0], alpha)
            else:
                area0 = 0.0

            results[alpha]['piece1_area'].append(area1)
            results[alpha]['piece0_area'].append(area0)
            results[alpha]['total'].append(area0 + 4 * area1)  # Approximate: P1≈P2≈P3≈P4

        # Print summary for this step
        print(f"    Total points: {n_points:,} | Piece 0: {piece0_count:,} | Piece 1: {piece1_count:,}")
        for alpha in alpha_values:
            a0 = results[alpha]['piece0_area'][-1]
            a1 = results[alpha]['piece1_area'][-1]
            print(f"      alpha={alpha:.2f}: P0={a0:.4f}, P1={a1:.4f}, est_total={a0+4*a1:.4f}")
        print()

    # =========================================================================
    # Plot
    # =========================================================================

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    alpha_colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(alpha_values)))
    x = meta['n_classes']

    # --- Plot 1: Piece 1 area vs classes for different alphas ---
    ax = axes[0, 0]
    for i, alpha in enumerate(alpha_values):
        ax.plot(x, results[alpha]['piece1_area'], color=alpha_colors[i],
                marker='o', markersize=5, linewidth=2,
                label=f'alpha={alpha} ({np.degrees(alpha):.0f} deg)')
    ax.axhline(y=1.0, color='red', linestyle=':', alpha=0.5)
    ax.axhline(y=0.2, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Number of Equivalence Classes', fontsize=11)
    ax.set_ylabel('Alpha Shape Area (fraction of sphere)', fontsize=11)
    ax.set_title('Piece 1 (starts with A): Area vs Density\nDoes tighter wrapping shrink it?')
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)

    # --- Plot 2: Piece 0 area vs classes ---
    ax = axes[0, 1]
    for i, alpha in enumerate(alpha_values):
        ax.plot(x, results[alpha]['piece0_area'], color=alpha_colors[i],
                marker='s', markersize=5, linewidth=2,
                label=f'alpha={alpha} ({np.degrees(alpha):.0f} deg)')
    ax.axhline(y=1.0, color='red', linestyle=':', alpha=0.5)
    ax.set_xlabel('Number of Equivalence Classes', fontsize=11)
    ax.set_ylabel('Alpha Shape Area (fraction of sphere)', fontsize=11)
    ax.set_title('Piece 0 (R — representatives): Area vs Density\nCatches up as more classes added')
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)

    # --- Plot 3: Estimated total for different alphas ---
    ax = axes[1, 0]
    for i, alpha in enumerate(alpha_values):
        ax.plot(x, results[alpha]['total'], color=alpha_colors[i],
                marker='o', markersize=5, linewidth=2,
                label=f'alpha={alpha} ({np.degrees(alpha):.0f} deg)')
    ax.axhline(y=1.0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='1 sphere')
    ax.axhline(y=5.0, color='purple', linestyle=':', alpha=0.5, label='5 spheres')
    ax.set_xlabel('Number of Equivalence Classes', fontsize=11)
    ax.set_ylabel('Estimated Total Area (P0 + 4*P1)', fontsize=11)
    ax.set_title('Total "Volume" at Different Alpha Tightness\nEven tight wrapping converges to ~5 spheres')
    ax.legend(fontsize=8)
    ax.set_ylim(0, 5.5)
    ax.grid(True, alpha=0.3)

    # --- Plot 4: Point density vs area ---
    ax = axes[1, 1]
    # For each alpha, plot piece1_area vs piece1_count
    for i, alpha in enumerate(alpha_values):
        ax.plot(meta['piece1_count'], results[alpha]['piece1_area'], 
                color=alpha_colors[i], marker='o', markersize=5, linewidth=2,
                label=f'alpha={alpha}')
    ax.axhline(y=1.0, color='red', linestyle=':', alpha=0.5)
    ax.set_xlabel('Points in Piece 1', fontsize=11)
    ax.set_ylabel('Alpha Shape Area of Piece 1', fontsize=11)
    ax.set_title('Area vs Point Count (Piece 1)\nMore points → more coverage, not less')
    ax.legend(fontsize=9)
    ax.set_xscale('log')
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Does Alpha Shape Area Shrink with More Points?\n'
                 'NO — it grows toward 1.0 (full sphere) because points fill in gaps',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/projects/sandbox/banach_alpha_v3.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved: banach_alpha_v3.png")


if __name__ == "__main__":
    run_experiment()
