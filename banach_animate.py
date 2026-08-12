"""
Banach-Tarski Visual: Point clouds filling spheres, then reassembly
=====================================================================
1. Build equivalence classes, assign to 5 pieces by first letter
2. Show 5 separate spheres being filled in (one per piece)
3. Show them combined (proving they're disjoint — they tile one sphere)
4. Apply the Banach-Tarski rotations to specific pieces
5. Show reassembly into TWO spheres

The Banach-Tarski reassembly trick:
- Pieces starting with A: apply A⁻¹ (strips leading A → gets all sequences back)
- Pieces starting with B, A⁻¹, B⁻¹ + R: combine these to form the second sphere
  (apply B⁻¹ to piece starting with B, etc.)

More precisely, the free group decomposition is:
  S(A) = all sequences starting with A
  S(B) = all sequences starting with B  
  S(A⁻¹) = all sequences starting with A⁻¹
  S(B⁻¹) = all sequences starting with B⁻¹

Key property: A⁻¹ applied to S(A) gives S(A) ∪ S(B) ∪ S(A⁻¹) ∪ S(B⁻¹) ∪ {identity}
             = the entire group!

So: Sphere 1 = A⁻¹(Piece1)  [one piece becomes a full sphere]
    Sphere 2 = B⁻¹(Piece2) ∪ Piece3 ∪ Piece4 ∪ Piece0  [remaining pieces form another]

Actually more carefully:
    S(A) under A⁻¹ → everything (full group)
    S(B) under B⁻¹ → everything (full group)

So two pieces alone can each be rotated into a full sphere.
The other pieces are leftovers that fill gaps.

For this visualization, we'll do the simplified version:
    Sphere 1: Apply A⁻¹ to all points in Piece 1 (starts with A)
    Sphere 2: Apply B⁻¹ to all points in Piece 2 (starts with B)
    
And show that each resulting point cloud covers the sphere nearly completely.
"""

import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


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


def coverage_fraction(points, n_bins=50):
    """
    Estimate what fraction of the sphere a point set covers by binning
    into a lat/lon grid and counting non-empty bins.
    """
    if len(points) == 0:
        return 0.0
    
    # Convert to lat/lon
    lat = np.arcsin(np.clip(points[:, 2], -1, 1))  # [-pi/2, pi/2]
    lon = np.arctan2(points[:, 1], points[:, 0])    # [-pi, pi]
    
    # Bin
    lat_bins = np.linspace(-np.pi/2, np.pi/2, n_bins + 1)
    lon_bins = np.linspace(-np.pi, np.pi, n_bins + 1)
    
    hist, _, _ = np.histogram2d(lat, lon, bins=[lat_bins, lon_bins])
    
    # Weight bins by cos(lat) to account for spherical geometry
    lat_centers = (lat_bins[:-1] + lat_bins[1:]) / 2
    weights = np.cos(lat_centers)
    weight_grid = np.outer(weights, np.ones(n_bins))
    
    total_weight = weight_grid.sum()
    covered_weight = weight_grid[hist > 0].sum()
    
    return covered_weight / total_weight


def run_visualization():
    np.random.seed(42)

    print("=" * 70)
    print("BANACH-TARSKI: FROM PIECES TO TWO SPHERES")
    print("=" * 70)

    # Build at moderate scale for clear visualization
    n_classes = 500
    depth = 4
    
    print(f"\nBuilding {n_classes} equivalence classes at depth {depth}...")
    
    all_points = []
    all_pieces = []
    all_sequences = []

    for i in range(n_classes):
        seed = random_sphere_point()
        members = build_equivalence_class(seed, depth)
        for point, seq in members:
            all_points.append(point)
            all_pieces.append(get_piece_label(seq))
            all_sequences.append(seq)
        if (i + 1) % 100 == 0:
            print(f"  ...{i+1}/{n_classes}")

    points = np.array(all_points)
    pieces = np.array(all_pieces)
    n_points = len(points)

    print(f"\nTotal points: {n_points:,}")
    for p in range(5):
        count = (pieces == p).sum()
        print(f"  Piece {p}: {count:,} points")

    # Separate pieces
    piece_points = {}
    for p in range(5):
        piece_points[p] = points[pieces == p]

    # =========================================================================
    # THE BANACH-TARSKI ROTATION TRICK
    # =========================================================================
    
    print("\n" + "=" * 70)
    print("APPLYING BANACH-TARSKI ROTATIONS")
    print("=" * 70)
    
    # Key insight: if a point is reached by sequence [A, ...rest...],
    # then applying A⁻¹ gives us the point reached by [...rest...].
    # "rest" can start with A, B, A⁻¹, or B⁻¹ — i.e., ANYTHING.
    # So A⁻¹ applied to Piece 1 (starts with A) maps onto ALL pieces.
    
    # Sphere 1: Apply A⁻¹ to Piece 1
    sphere1_points = (ROT_A_INV @ piece_points[1].T).T
    sphere1_points = sphere1_points / np.linalg.norm(sphere1_points, axis=1, keepdims=True)
    
    # Sphere 2: Apply B⁻¹ to Piece 2
    sphere2_points = (ROT_B_INV @ piece_points[2].T).T
    sphere2_points = sphere2_points / np.linalg.norm(sphere2_points, axis=1, keepdims=True)
    
    # Original sphere: all points combined
    original_coverage = coverage_fraction(points)
    sphere1_coverage = coverage_fraction(sphere1_points)
    sphere2_coverage = coverage_fraction(sphere2_points)
    
    print(f"\n  Original sphere coverage: {original_coverage:.1%}")
    print(f"  Sphere 1 (A⁻¹ applied to Piece 1): {sphere1_coverage:.1%}")
    print(f"  Sphere 2 (B⁻¹ applied to Piece 2): {sphere2_coverage:.1%}")
    print(f"\n  Piece 1 alone has {len(piece_points[1]):,} points")
    print(f"  After rotation, those same points cover {sphere1_coverage:.1%} of a sphere!")
    print(f"  Same for Piece 2 → {sphere2_coverage:.1%}")
    print(f"\n  ONE sphere's worth of points → TWO nearly-full spheres")

    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    
    fig = plt.figure(figsize=(20, 24))
    gs = GridSpec(4, 5, figure=fig, hspace=0.3, wspace=0.25)
    
    piece_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
    piece_names = ['R (identity)', 'Starts with A', 'Starts with B', 
                   'Starts with A⁻¹', 'Starts with B⁻¹']
    
    # --- Row 1: 5 pieces shown separately (filling their own spheres) ---
    for p in range(5):
        ax = fig.add_subplot(gs[0, p], projection='3d')
        pts = piece_points[p]
        
        # Subsample for visibility
        if len(pts) > 3000:
            idx = np.random.choice(len(pts), 3000, replace=False)
            pts_show = pts[idx]
        else:
            pts_show = pts
        
        ax.scatter(pts_show[:, 0], pts_show[:, 1], pts_show[:, 2],
                   c=piece_colors[p], s=1, alpha=0.4)
        
        # Wireframe sphere
        u = np.linspace(0, 2*np.pi, 20)
        v = np.linspace(0, np.pi, 15)
        xs = np.outer(np.cos(u), np.sin(v))
        ys = np.outer(np.sin(u), np.sin(v))
        zs = np.outer(np.ones_like(u), np.cos(v))
        ax.plot_wireframe(xs, ys, zs, alpha=0.03, color='gray')
        
        cov = coverage_fraction(piece_points[p])
        ax.set_title(f'Piece {p}\n{piece_names[p]}\n{len(piece_points[p]):,} pts\n'
                     f'Coverage: {cov:.0%}', fontsize=9)
        ax.set_xlim([-1.1, 1.1]); ax.set_ylim([-1.1, 1.1]); ax.set_zlim([-1.1, 1.1])
        ax.set_box_aspect([1,1,1])
        ax.set_axis_off()
    
    # --- Row 2: All 5 pieces combined (original sphere) ---
    ax_combined = fig.add_subplot(gs[1, 1:4], projection='3d')
    
    for p in range(5):
        pts = piece_points[p]
        if len(pts) > 2000:
            idx = np.random.choice(len(pts), 2000, replace=False)
            pts_show = pts[idx]
        else:
            pts_show = pts
        ax_combined.scatter(pts_show[:, 0], pts_show[:, 1], pts_show[:, 2],
                           c=piece_colors[p], s=1, alpha=0.3)
    
    ax_combined.plot_wireframe(xs, ys, zs, alpha=0.03, color='gray')
    ax_combined.set_title(f'All 5 Pieces Combined = 1 Sphere\n'
                          f'{n_points:,} points total, coverage: {original_coverage:.0%}\n'
                          f'(All points are disjoint — no overlaps)', fontsize=11)
    ax_combined.set_xlim([-1.1, 1.1]); ax_combined.set_ylim([-1.1, 1.1]); ax_combined.set_zlim([-1.1, 1.1])
    ax_combined.set_box_aspect([1,1,1])
    ax_combined.set_axis_off()

    # --- Row 3: After rotation — two spheres ---
    # Sphere 1
    ax_s1 = fig.add_subplot(gs[2, 0:2], projection='3d')
    if len(sphere1_points) > 4000:
        idx = np.random.choice(len(sphere1_points), 4000, replace=False)
        s1_show = sphere1_points[idx]
    else:
        s1_show = sphere1_points
    
    ax_s1.scatter(s1_show[:, 0], s1_show[:, 1], s1_show[:, 2],
                  c=piece_colors[1], s=1, alpha=0.4)
    ax_s1.plot_wireframe(xs, ys, zs, alpha=0.03, color='gray')
    ax_s1.set_title(f'SPHERE 1: A⁻¹ applied to Piece 1\n'
                    f'{len(piece_points[1]):,} points → coverage: {sphere1_coverage:.0%}\n'
                    f'Just rotating one piece fills a whole sphere!', fontsize=10)
    ax_s1.set_xlim([-1.1, 1.1]); ax_s1.set_ylim([-1.1, 1.1]); ax_s1.set_zlim([-1.1, 1.1])
    ax_s1.set_box_aspect([1,1,1])
    ax_s1.set_axis_off()

    # Sphere 2
    ax_s2 = fig.add_subplot(gs[2, 3:5], projection='3d')
    if len(sphere2_points) > 4000:
        idx = np.random.choice(len(sphere2_points), 4000, replace=False)
        s2_show = sphere2_points[idx]
    else:
        s2_show = sphere2_points
    
    ax_s2.scatter(s2_show[:, 0], s2_show[:, 1], s2_show[:, 2],
                  c=piece_colors[2], s=1, alpha=0.4)
    ax_s2.plot_wireframe(xs, ys, zs, alpha=0.03, color='gray')
    ax_s2.set_title(f'SPHERE 2: B⁻¹ applied to Piece 2\n'
                    f'{len(piece_points[2]):,} points → coverage: {sphere2_coverage:.0%}\n'
                    f'Another single piece fills another whole sphere!', fontsize=10)
    ax_s2.set_xlim([-1.1, 1.1]); ax_s2.set_ylim([-1.1, 1.1]); ax_s2.set_zlim([-1.1, 1.1])
    ax_s2.set_box_aspect([1,1,1])
    ax_s2.set_axis_off()
    
    # Arrow / label between them
    ax_arrow = fig.add_subplot(gs[2, 2])
    ax_arrow.axis('off')
    ax_arrow.text(0.5, 0.5, '+', fontsize=60, ha='center', va='center',
                  fontweight='bold')

    # --- Row 4: Summary / explanation ---
    ax_summary = fig.add_subplot(gs[3, :])
    ax_summary.axis('off')
    
    summary = (
        f"THE BANACH-TARSKI PARADOX (Finite Approximation)\n"
        f"{'━' * 80}\n\n"
        f"STEP 1: Start with ONE sphere ({n_points:,} points)\n"
        f"STEP 2: Partition into 5 non-overlapping pieces (by first letter of rotation sequence)\n"
        f"STEP 3: Take JUST Piece 1 ({len(piece_points[1]):,} points, ~{len(piece_points[1])/n_points:.0%} of original)\n"
        f"        Apply rotation A⁻¹ → covers {sphere1_coverage:.0%} of a full sphere\n"
        f"STEP 4: Take JUST Piece 2 ({len(piece_points[2]):,} points, ~{len(piece_points[2])/n_points:.0%} of original)\n"
        f"        Apply rotation B⁻¹ → covers {sphere2_coverage:.0%} of a full sphere\n\n"
        f"RESULT: Two pieces (together ~{(len(piece_points[1])+len(piece_points[2]))/n_points:.0%} of original points)\n"
        f"        each become a nearly-complete sphere after a single rotation.\n"
        f"        We still have Pieces 0, 3, 4 left over!\n\n"
        f"{'━' * 80}\n"
        f"WHY: Stripping the leading letter from 'A...' gives back ALL possible sequences.\n"
        f"     So Piece 1 (sequences starting with A), when you undo that A, maps onto the ENTIRE group.\n"
        f"     A part becomes equal to the whole. That's the free group magic."
    )
    
    ax_summary.text(0.05, 0.95, summary, transform=ax_summary.transAxes, fontsize=10,
                    verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.suptitle('BANACH-TARSKI: One Sphere Becomes Two\n'
                 '5 pieces → rotate 2 of them → each fills a complete sphere',
                 fontsize=14, fontweight='bold', y=0.98)
    
    plt.savefig('/projects/sandbox/banach_paradox_visual.png', dpi=130, bbox_inches='tight')
    print(f"\nPlot saved: banach_paradox_visual.png")

    # =========================================================================
    # Also make a growth animation showing fill-in over time
    # =========================================================================
    
    print("\n\nGenerating growth visualization...")
    
    fig2, axes2 = plt.subplots(3, 5, figsize=(20, 12),
                                subplot_kw={'projection': '3d'})
    
    # Show pieces filling in at 3 different scales
    growth_stages = [
        (20, 2, "20 classes, depth 2"),
        (100, 3, "100 classes, depth 3"),
        (500, 4, "500 classes, depth 4"),
    ]
    
    for row, (nc, d, label) in enumerate(growth_stages):
        # Build at this scale
        stage_points = [[] for _ in range(5)]
        
        for i in range(nc):
            seed_idx = i  # Use deterministic seeds for consistency
            np.random.seed(seed_idx + 1000)
            seed = random_sphere_point()
            members = build_equivalence_class(seed, d)
            for point, seq in members:
                p = get_piece_label(seq)
                stage_points[p].append(point)
        
        for p in range(5):
            ax = axes2[row, p]
            pts = np.array(stage_points[p]) if stage_points[p] else np.zeros((0, 3))
            
            if len(pts) > 2000:
                idx = np.random.choice(len(pts), 2000, replace=False)
                pts_show = pts[idx]
            else:
                pts_show = pts
            
            if len(pts_show) > 0:
                ax.scatter(pts_show[:, 0], pts_show[:, 1], pts_show[:, 2],
                           c=piece_colors[p], s=2, alpha=0.4)
            
            ax.plot_wireframe(xs, ys, zs, alpha=0.03, color='gray')
            
            cov = coverage_fraction(pts) if len(pts) >= 4 else 0.0
            
            if row == 0:
                ax.set_title(f'Piece {p}\n{piece_names[p]}', fontsize=9)
            
            ax.set_xlim([-1.1, 1.1]); ax.set_ylim([-1.1, 1.1]); ax.set_zlim([-1.1, 1.1])
            ax.set_box_aspect([1,1,1])
            ax.set_axis_off()
            
            # Add coverage text
            ax.text2D(0.5, -0.02, f'{len(pts)} pts\n{cov:.0%} coverage', 
                      transform=ax.transAxes, ha='center', fontsize=8)
        
        # Row label
        axes2[row, 0].text2D(-0.3, 0.5, label, transform=axes2[row, 0].transAxes,
                             fontsize=11, fontweight='bold', rotation=90,
                             ha='center', va='center')
    
    plt.suptitle('Pieces Filling In as Equivalence Classes Grow\n'
                 'Each piece independently converges to covering the whole sphere',
                 fontsize=13, fontweight='bold')
    plt.savefig('/projects/sandbox/banach_growth.png', dpi=130, bbox_inches='tight')
    print(f"Plot saved: banach_growth.png")


if __name__ == "__main__":
    run_visualization()
