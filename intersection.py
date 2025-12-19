import numpy as np
import matplotlib.pyplot as plt
import random
from itertools import combinations
from collections import Counter
from scipy.signal import find_peaks
from sklearn.cluster import DBSCAN


def find_most_common_colors(color_list):
    """
    Round RGB values to nearest integer and find most common colors with frequencies.
    
    Args:
        color_list: List of numpy arrays with RGB values
        
    Returns:
        List of tuples: [(color, frequency), ...] sorted by frequency
    """
    # Round each color to nearest integer and convert to tuple
    rounded_colors = [tuple(np.round(color).astype(int)) for color in color_list]
    
    # Count frequencies
    color_counts = Counter(rounded_colors)
    
    # Sort by frequency (most common first)
    sorted_colors = color_counts.most_common()
    
    # Print results
    
    return sorted_colors

def analyze_line_intersections_simple(color_pairs, max_distance, line_tol, rgb_bounds=(0, 260), num_pairs=60000):
    """
    Analyze line intersections from simple color pairs.
    
    Args:
        color_pairs: List of tuples [(before_color, after_color), ...]
                    where each color is (r, g, b)
        num_pairs: Number of random pairs to test
        max_distance: Maximum total distance for valid intersections
        rgb_bounds: Valid RGB range for intersections
    """
    # Convert color pairs to line segments (point + direction)
    lines = []
    for i, (color_b, color_a) in enumerate(color_pairs):
        point_b = np.array(color_b)  # Outside point
        point_a = np.array(color_a)  # Inside point
        direction_vector = point_a - point_b
        lines.append((point_b, direction_vector))
    
    return find_line_intersections_3d_with_bounds(lines, line_tol, num_pairs, max_distance, rgb_bounds)

def find_line_intersections_3d_with_bounds(lines, line_tol, num_pairs=60000, max_distance=1, rgb_bounds=(0, 260), visualize = False):
    """
    Find intersections between random pairs of transition lines in 3D RGB space
    with bounds checking.
    """
    # Randomly select pairs
    if len(lines) < 2:
        print("Need at least 2 lines for intersection analysis")
        return [], []
    
    pairs = list(combinations(range(len(lines)), 2))
    
    intersections = []
    valid_pairs = []
    
    for (idx1, idx2) in pairs:
        if idx1 == idx2:
            continue
            
        p1, d1 = lines[idx1]
        p2, d2 = lines[idx2]
        
        # Normalize direction vectors
        d1_norm = d1 / np.linalg.norm(d1)
        d2_norm = d2 / np.linalg.norm(d2)
        
        # Find closest points between the two lines
        intersection_point = find_closest_point_3d(p1, d1_norm, p2, d2_norm, line_tol)
        
        if intersection_point is not None:
            # Check if intersection is within RGB bounds
            if (rgb_bounds[0] <= intersection_point[0] <= rgb_bounds[1] and
                rgb_bounds[0] <= intersection_point[1] <= rgb_bounds[1] and
                rgb_bounds[0] <= intersection_point[2] <= rgb_bounds[1]):
                
                # Calculate distances from intersection to both lines
                dist1 = distance_point_to_line(intersection_point, p1, d1_norm)
                dist2 = distance_point_to_line(intersection_point, p2, d2_norm)
                total_distance = dist1 + dist2
                
                if total_distance <= max_distance:
                    intersections.append(intersection_point)
                    valid_pairs.append((idx1, idx2, total_distance))
                    
                    if len(intersections) >= num_pairs:
                        break
    
    # Plot the intersections
    if visualize:
        plot_intersections_3d_with_bounds(intersections, valid_pairs, lines, max_distance, rgb_bounds)
    
    return intersections, valid_pairs

def plot_intersections_3d_with_bounds(intersections, valid_pairs, lines, max_distance, rgb_bounds):
    """
    Plot all intersection points in 3D RGB space with bounds.
    """
    if not intersections:
        print("No valid intersections found!")
        return
    
    intersections = np.array(intersections)
    
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot intersection points
    ax.scatter(intersections[:, 0], intersections[:, 1], intersections[:, 2],
                        color='black', marker='o', s=15, alpha=0.8,
                        label=f'Intersection Points (n={len(intersections)})')
    
    # Plot a few representative lines (clipped to bounds)
    num_lines_to_plot = min(10, len(lines))
    line_indices = random.sample(range(len(lines)), num_lines_to_plot)
    
    colors = plt.cm.tab10(np.linspace(0, 1, num_lines_to_plot))
    
    for i, idx in enumerate(line_indices):
        p, d, info = lines[idx]
        # Extend line but clip to reasonable bounds
        t = np.linspace(-100, 100, 200)
        line_points = p + np.outer(t, d / np.linalg.norm(d))
        
        # Clip points to RGB bounds for display
        line_points = np.clip(line_points, rgb_bounds[0], rgb_bounds[1])
        
        ax.plot(line_points[:, 0], line_points[:, 1], line_points[:, 2],
               color=colors[i], linewidth=1, alpha=0.3, label=f'Line {idx}')
    
    # Set labels and limits with bounds
    ax.set_xlabel('Red')
    ax.set_ylabel('Green')
    ax.set_zlabel('Blue')
    ax.set_xlim(rgb_bounds[0], rgb_bounds[1])
    ax.set_ylim(rgb_bounds[0], rgb_bounds[1])
    ax.set_zlim(rgb_bounds[0], rgb_bounds[1])
    ax.set_title(f'Watermark Color Intersections (Max Distance: {max_distance})\n{len(intersections)} valid intersections from {len(valid_pairs)} pairs')
    
    # Add statistics
    if len(intersections) > 0:
        median_point = np.median(intersections, axis=0)
        mean_point = np.mean(intersections, axis=0)
        
        ax.scatter([median_point[0]], [median_point[1]], [median_point[2]],
                  c='red', marker='X', s=200, label=f'Median: {median_point.astype(int)}')
        ax.scatter([mean_point[0]], [mean_point[1]], [mean_point[2]],
                  c='green', marker='X', s=200, label=f'Mean: {mean_point.astype(int)}')
        
        print(f"\n=== INTERSECTION ANALYSIS ===")
        print(f"Total intersections found: {len(intersections)}")
        print(f"Median intersection point: {median_point.astype(int)}")
        print(f"Mean intersection point: {mean_point.astype(int)}")
        print(f"Standard deviation: {np.std(intersections, axis=0).astype(int)}")
        
        # Find dense clusters
        if len(intersections) > 10:
            find_dense_clusters(intersections)
    
    ax.legend()
    plt.tight_layout()
    plt.show()
    
    # Print some pair information
    print(f"\n=== SAMPLE PAIRS ===")
    for i, (idx1, idx2, dist) in enumerate(valid_pairs[:5]):
        p1, d1, info1 = lines[idx1]
        p2, d2, info2 = lines[idx2]
        print(f"Pair {i+1}: Lines {idx1} & {idx2}, Distance: {dist:.2f}")
        print(f"  Line {idx1}: {info1['color_b']} -> {info1['color_a']}")
        print(f"  Line {idx2}: {info2['color_b']} -> {info2['color_a']}")

# Keep the helper functions the same

l2_distance = lambda c1, c2: np.sqrt(sum((a - b) ** 2 for a, b in zip(c1, c2)))

def find_closest_point_3d(p1, d1, p2, d2, line_tol):
    """Find the midpoint between closest points on two lines in 3D space."""
    w0 = p1 - p2
    a = np.dot(d1, d1)
    b = np.dot(d1, d2)
    c = np.dot(d2, d2)
    d_val = np.dot(d1, w0)
    e_val = np.dot(d2, w0)
    denominator = a * c - b * b
    
    if abs(denominator) < 1e-10:
        return None
    if l2_distance(d1, d2) < line_tol and l2_distance(w0, (0, 0, 0)) < 15:
        #print("super similar lines detected, skipping")
        return None
    
    t = (b * e_val - c * d_val) / denominator
    s = (a * e_val - b * d_val) / denominator
    
    closest_point1 = p1 + t * d1
    closest_point2 = p2 + s * d2
    midpoint = (closest_point1 + closest_point2) / 2
    
    return midpoint


def find_dense_clusters(points, eps=20, min_samples=5):
    """Find dense clusters using DBSCAN."""
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(points)
    labels = clustering.labels_
    unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
    
    if len(unique_labels) > 0:
        print(f"\n=== CLUSTER ANALYSIS ===")
        for label, count in zip(unique_labels, counts):
            cluster_points = points[labels == label]
            cluster_center = np.median(cluster_points, axis=0)
            print(f"Cluster {label}: {count} points, Center: {cluster_center.astype(int)}")


def distance_point_to_line(point, line_point, line_direction):
    """
    Calculate shortest distance from a point to a line in 3D space.
    """
    # Vector from line point to our point
    v = point - line_point
    
    # Project v onto line direction
    projection = np.dot(v, line_direction)
    
    # Closest point on line
    closest_point = line_point + projection * line_direction
    
    # Distance
    distance = np.linalg.norm(point - closest_point)
    
    return distance

def calculate_alpha(original, observed, watermark_color):
    """
    Calculate alpha that minimizes: observed = alpha * watermark + (1-alpha) * original
    Rearranging: alpha = (observed - original) / (watermark - original)
    
    Returns average alpha across RGB channels
    """
    original = np.array(original, dtype=float)
    observed = np.array(observed, dtype=float)
    watermark = np.array(watermark_color, dtype=float)
    
    # Calculate alpha for each channel: alpha = (observed - original) / (watermark - original)
    denominator = watermark - original
    numerator = observed - original
    
    # Avoid division by zero
    valid_channels = np.abs(denominator) > 1e-6
    
    if not np.any(valid_channels):
        return None  # Can't calculate alpha
    
    alphas = numerator[valid_channels] / denominator[valid_channels]
    
    # Return average alpha across valid channels
    return np.mean(alphas)

def analyze_alphas(transitions, watermark_color):
    """
    Calculate alpha for all transitions and plot distribution
    
    Args:
        transitions: List of tuples [(original_rgb, observed_rgb), ...]
        watermark_color: Tuple (r, g, b) of the watermark color
    """
    alphas = []
    
    for original, observed in transitions:
        alpha = calculate_alpha(original, observed, watermark_color)
        if alpha is not None:
            alphas.append(alpha)
    
    alphas = np.array(alphas)
    #print(np.sort(alphas))
    
    # Print statistics
    """
    print(f"Alpha statistics:")
    print(f"  Mean: {np.mean(alphas):.4f}")
    print(f"  Median: {np.median(alphas):.4f}")
    print(f"  Std: {np.std(alphas):.4f}")
    print(f"  Min: {np.min(alphas):.4f}")
    print(f"  Max: {np.max(alphas):.4f}")"""
    
    # Plot 1D distribution
    """
    plt.figure(figsize=(12, 6))
    
    # Scatter plot on a line
    plt.subplot(2, 1, 1)
    plt.scatter(alphas, np.zeros_like(alphas), alpha=0.5, s=50)
    plt.yticks([])
    plt.xlabel('Alpha value')
    plt.title('Alpha values (1D scatter)')
    plt.grid(True, alpha=0.3)
    plt.axvline(x=np.mean(alphas), color='red', linestyle='--', label=f'Mean: {np.mean(alphas):.4f}')
    plt.legend()
    
    # Histogram
    
    plt.subplot(2, 1, 2)
    plt.hist(alphas, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Alpha value')
    plt.ylabel('Frequency')
    plt.title('Alpha distribution (histogram)')
    plt.axvline(x=np.mean(alphas), color='red', linestyle='--', label=f'Mean: {np.mean(alphas):.4f}')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.show()"""
    rounded = np.round(alphas, 2)
    values_between = rounded[(rounded > 0) & (rounded < 1)]
    if values_between.size == 0:
        return []
    return gaussian_mode_peaks(values_between)

# Usage:
def gaussian_mode_peaks(arr, std=0.05, threshold_distance=0.03):
    # Create a fine grid over the range of the data
    x = np.linspace(np.min(arr) - 0.1, np.max(arr) + 0.1, 5000)
    
    # Sum of Gaussians
    density = np.zeros_like(x)
    for point in arr:
        density += np.exp(-0.5 * ((x - point) / std) ** 2)
    
    # Find peaks in the density curve
    peak_indices, _ = find_peaks(density)
    peak_heights = density[peak_indices]

    # If no peaks detected, just return None
    if len(peak_indices) == 0:
        return None

    # Sort peaks by height (highest first)
    sorted_idx = np.argsort(peak_heights)[::-1]
    peak_positions = x[peak_indices[sorted_idx]]
    peak_values = peak_heights[sorted_idx]

    # Case 1: only one peak found
    if len(peak_positions) == 1:
        return [peak_positions[0]]

    # Case 2: Compare first and second peak distance
    if abs(peak_positions[0] - peak_positions[1]) < threshold_distance:
        return [peak_positions[0]]
    else:
        return [peak_positions[0], peak_positions[1]]

def get_candidate_alpha_and_colors(qualified_transitions, lower_tolerance = False, previous_colors = []):
    """
    Given qualified transitions, find candidate watermark colors and alphas.
    
    Args:
        qualified_transitions: List of tuples [(before_color, after_color), ...]
    """
    distance = 2 if not lower_tolerance else 5
    line_tol = 0.2 if not lower_tolerance else 0.1

    intersections, valid_pairs = analyze_line_intersections_simple(qualified_transitions, max_distance=distance, line_tol=line_tol)


    colors = find_most_common_colors(intersections)

    most_likely_colors = []
    most_likely_alphas = []

    total = 0
    for color, freq in colors:  # Top 20 colors
        if color in previous_colors:
            continue
        should_skip = False
        for al_color in most_likely_colors:
            if l2_distance(color, al_color) < 10:
                should_skip = True
                break 
        if should_skip:
            continue
        alphas = analyze_alphas(qualified_transitions, color)
        if alphas == []:
            continue
        total += 1
        

        for alpha in alphas:
            most_likely_colors.append(color)
            most_likely_alphas.append(alpha)
        if total >= 20:
            break
    return most_likely_alphas, most_likely_colors



