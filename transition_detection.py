from matplotlib import pyplot as plt
import numpy as np
from scipy import ndimage

def l2_distance(color1, color2):
    """Calculate L2 distance between two colors"""
    return np.sqrt(np.sum((color1 - color2) ** 2))

class WatermarkAnalyzerMixin:
    def analyze_watermark_transitions_2d(self, visualize_transitions=False):
        """
        Find and analyze rows AND columns with sharp transitions BOTH INTO AND OUT OF uniform watermark regions.
        """
        # Create binary mask of user_color pixels
        user_color_mask = np.all(self.watermark_pixels == self.user_color, axis=-1)
        
        # Find connected components
        labeled_mask, num_features = ndimage.label(user_color_mask)
        
        if num_features == 0:
            print("No user_color regions found!")
            return
        
        qualified_transitions = []
        
        # Analyze rows for both entry and exit transitions
        print("=== ANALYZING ROWS ===")
        row_transitions_entry = self.analyze_direction(labeled_mask, num_features, 'row', transition_type='entry')
        row_transitions_exit = self.analyze_direction(labeled_mask, num_features, 'row', transition_type='exit')
        qualified_transitions.extend(row_transitions_entry)
        qualified_transitions.extend(row_transitions_exit)
        
        # Analyze columns for both entry and exit transitions
        print("\n=== ANALYZING COLUMNS ===")
        col_transitions_entry = self.analyze_direction(labeled_mask, num_features, 'column', transition_type='entry')
        col_transitions_exit = self.analyze_direction(labeled_mask, num_features, 'column', transition_type='exit')
        qualified_transitions.extend(col_transitions_entry)
        qualified_transitions.extend(col_transitions_exit)
        
        if not qualified_transitions:
            print("No sharp transitions found in any direction!")
            return
        
        # Print all found transitions
        #self.print_all_transitions(qualified_transitions)
        
        # Plot both types of transitions
        if visualize_transitions:
            self.plot_qualified_transitions_2d_both_types(qualified_transitions)
        
        return qualified_transitions

    def analyze_direction(self, labeled_mask, num_features, direction, transition_type='entry'):
        """
        Analyze either rows or columns for sharp transitions.
        
        Args:
            transition_type: 'entry' (no-watermark -> watermark) or 'exit' (watermark -> no-watermark)
        """
        qualified = []
        
        for group_id in range(1, num_features + 1):
            group_mask = (labeled_mask == group_id)
            
            if direction == 'row':
                # Analyze rows - get all y coordinates in this group
                group_y, group_x = np.where(group_mask)
                if len(group_y) == 0:
                    continue
                unique_lines = np.unique(group_y)
                
                def get_row_coords(row_y):
                    # Get all x coordinates where this row has the group_id
                    return np.where((labeled_mask[row_y, :] == group_id))[0]
                
                get_line_coords = get_row_coords
                
            else:
                # Analyze columns - get all x coordinates in this group  
                group_y, group_x = np.where(group_mask)
                if len(group_x) == 0:
                    continue
                unique_lines = np.unique(group_x)
                
                def get_col_coords(col_x):
                    # Get all y coordinates where this column has the group_id
                    return np.where((labeled_mask[:, col_x] == group_id))[0]
                
                get_line_coords = get_col_coords
            
            for line in unique_lines:
                line_coords = get_line_coords(line)
                
                if len(line_coords) < 10:  # Skip very small regions
                    continue
                    
                # Find boundaries in this line
                line_start = np.min(line_coords)
                line_end = np.max(line_coords)
                
                # Check if this line qualifies based on sharp transition criteria
                qualifies,transition_info = self.check_sharp_transition_2d(line, line_start, line_end, direction, transition_type)
                
                if qualifies:
                    qualified.append(transition_info)
        
        return qualified

    def check_sharp_transition_2d(self, line_pos, line_start, line_end, direction,
                                transition_type='entry'):
        """
        Check a sharp transition with tolerance: the transition border can shift
        up to ±5 pixels from the given line_start or line_end.
        """

        # Possible shifts to test
        shifts = range(-5, 6)  # -5..+5

        for shift in shifts:
            # Compute shifted boundaries
            if transition_type == 'entry':
                start = line_start + shift
                end   = line_end   # unchanged
            else:
                start = line_start  # unchanged
                end   = line_end + shift

            # Run the normal detection logic for this shifted boundary
            ok, info = self._check_transition_single(
                line_pos=line_pos,
                line_start=start,
                line_end=end,
                direction=direction,
                transition_type=transition_type
            )

            if ok:
                # include the applied shift in the returned info
                info["applied_shift"] = shift
                return True, info

        # If none of the shifted versions passes
        return False, None

    def _check_transition_single(self, line_pos, line_start, line_end, direction, transition_type='entry'):
        """
        Check if a row or column has a sharp transition into OR out of a uniform watermark region.
        
        Args:
            transition_type: 'entry' (no-watermark -> watermark) or 'exit' (watermark -> no-watermark)
        """
        # Get the line data
        if direction == 'row':
            line_data = self.original_frame[line_pos, :]
        else:  # column
            line_data = self.original_frame[:, line_pos]
        
        if transition_type == 'entry':
            # ENTRY: no-watermark -> watermark
            # Pixel b: last pixel before watermark (outside)
            pixel_b_pos = line_start -1
            # Pixel a: second pixel inside watermark
            pixel_a_pos = line_start + 2
            
            # Colors: outside -> inside
            color_b = line_data[pixel_b_pos]  # Outside color
            color_a = line_data[pixel_a_pos]  # Inside color
            
            # Uniform regions: outside (before b) and inside (after a)
            outside_pixels = [pixel_b_pos - i for i in range(4)]  # pixel_b + previous 5 pixels
            inside_pixels = [pixel_a_pos + i for i in range(4)]   # pixel_a + next 5 pixels
            
        else:  # exit
            # EXIT: watermark -> no-watermark
            # Pixel b: last pixel inside watermark (before exit)
            pixel_b_pos = line_end - 2
            # Pixel a: first pixel outside watermark (after exit)
            pixel_a_pos = line_end + 1
            
            # Colors: inside -> outside (REVERSED from entry)
            color_b = line_data[pixel_b_pos]  # Inside color (last inside)
            color_a = line_data[pixel_a_pos]  # Outside color (first outside)
            
            # Uniform regions: inside (before b) and outside (after a)
            outside_pixels = [pixel_a_pos + i for i in range(4)]   # pixel_a + next 5 pixels
            inside_pixels = [pixel_b_pos - i for i in range(4)]    # pixel_b + previous 5 pixels
        
        # Check if we have enough pixels for analysis
        min_inside = min(inside_pixels)
        max_inside = max(inside_pixels)
        min_outside = min(outside_pixels)
        max_outside = max(outside_pixels)
        
        if (min_inside < 0 or max_inside >= len(line_data) or 
            min_outside < 0 or max_outside >= len(line_data)):

            return False, None
        
        # Get colors and grayscale intensities
        def get_grayscale(pixel):
            return np.mean(pixel)
        
        intensity_b = get_grayscale(color_b)
        intensity_a = get_grayscale(color_a)
        
        # Criterion 1: Intensity difference >= 30
        if abs(intensity_a - intensity_b) < 30:
            return False, None
        
        # Criterion 2: Uniformity inside watermark region
        inside_colors = [line_data[x] for x in inside_pixels]
        inside_differencies = [l2_distance(color, color_a) for color in inside_colors]
        if transition_type == "exit":
            inside_differencies = [l2_distance(color, color_b) for color in inside_colors]
        inside_max_diff = max(inside_differencies)
        
        if inside_max_diff > 7:
            return False, None
        
        # Criterion 3: Uniformity outside watermark region
        outside_colors = [line_data[x] for x in outside_pixels]
        outside_differencies = [l2_distance(color, color_b) for color in outside_colors]
        if transition_type == "exit":
            outside_differencies = [l2_distance(color, color_a) for color in outside_colors]
        outside_max_diff = max(outside_differencies)
        
        if outside_max_diff > 7:
            return False, None
        
        # Calculate crop boundaries (20 pixels padding)  
        
        transition_info = {
            'pixel_b_pos': pixel_b_pos,
            'pixel_a_pos': pixel_a_pos,
            'intensity_b': intensity_b,
            'intensity_a': intensity_a,
            'color_b': color_b,
            'color_a': color_a,
            'crop_start': max(0, line_start - 20),
            'crop_end': min(len(line_data), line_end + 20),
            'direction': direction,     
            'transition_type': transition_type,
            'line_pos': line_pos,
            'line_start': line_start,
            'line_end': line_end
        }
        
        return True, transition_info

    def plot_qualified_transitions_2d_both_types(self, qualified_transitions):
        """
        Plot both entry and exit transitions (up to 5 of each type).
        """
        # Separate entry and exit transitions
        
        # Take up to 5 of each type
        entry_to_plot = qualified_transitions[:5]
        exit_to_plot = qualified_transitions[-5:]
        
        # Plot entry transitions
        if entry_to_plot:
            print("\n=== PLOTTING ENTRY TRANSITIONS (no-watermark -> watermark) ===")
            self.plot_qualified_transitions_2d(entry_to_plot, title_suffix=" - Entry Transitions")
        
        # Plot exit transitions  
        if exit_to_plot:
            print("\n=== PLOTTING EXIT TRANSITIONS (watermark -> no-watermark) ===")
            self.plot_qualified_transitions_2d(exit_to_plot, title_suffix=" - Exit Transitions")

    def plot_qualified_transitions_2d(self, qualified_transitions, title_suffix=""):
        """
        Modified plotting function to handle both transition types.
        """
        if not qualified_transitions:
            return
            
        num_plots = min(5, len(qualified_transitions))
        fig, axes = plt.subplots(num_plots, 2, figsize=(15, 4 * num_plots))
        
        if num_plots == 1:
            axes = [axes]
        
        for idx in range(num_plots):
            transition_info = qualified_transitions[idx]
            direction = transition_info['direction']
            is_exit = transition_info['transition_type'] == 'exit'
            line_pos = transition_info['line_pos']
            line_start = transition_info['line_start']
            line_end = transition_info['line_end']
            group_id = 0
            
            # Get cropped line data
            crop_start = transition_info['crop_start']
            crop_end = transition_info['crop_end']
            
            if direction == 'row':
                cropped_line = self.original_frame[line_pos, crop_start:crop_end]
            else:  # column
                cropped_line = self.original_frame[crop_start:crop_end, line_pos]
            
            # Convert absolute positions to relative positions within crop
            line_start_rel = line_start - crop_start
            line_end_rel = line_end - crop_start
            pixel_b_rel = transition_info['pixel_b_pos'] - crop_start
            pixel_a_rel = transition_info['pixel_a_pos'] - crop_start
            
            x_positions = np.arange(len(cropped_line))
            
            # Plot 1: RGB intensities
            ax1 = axes[idx][0] if num_plots > 1 else axes[0]
            ax1.plot(x_positions, cropped_line[:, 0], 'r-', label='Red', linewidth=2, alpha=0.7)
            ax1.plot(x_positions, cropped_line[:, 1], 'g-', label='Green', linewidth=2, alpha=0.7)
            ax1.plot(x_positions, cropped_line[:, 2], 'b-', label='Blue', linewidth=2, alpha=0.7)
            
            # Mark key points with appropriate labels for entry/exit
            if is_exit:
                ax1.axvline(x=pixel_b_rel, color='orange', linestyle='--', linewidth=2, label='Last inside')
                ax1.axvline(x=pixel_a_rel, color='purple', linestyle='--', linewidth=2, label='First outside')
            else:
                ax1.axvline(x=pixel_b_rel, color='black', linestyle='--', linewidth=2, label='Last outside')
                ax1.axvline(x=pixel_a_rel, color='purple', linestyle='--', linewidth=2, label='First inside')
            
            # Shade watermark region
            ax1.axvspan(line_start_rel, line_end_rel, alpha=0.2, color='red', label='Watermark Region')
            
            ax1.set_xlabel('Pixel Position')
            ax1.set_ylabel('Color Intensity')
            trans_type_label = "Exit" if is_exit else "Entry"
            ax1.set_title(f'{direction.title()} {line_pos}, Group {group_id} ({trans_type_label}){title_suffix}')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Grayscale intensity
            ax2 = axes[idx][1] if num_plots > 1 else axes[1]
            grayscale_intensity = np.mean(cropped_line, axis=1)
            ax2.plot(x_positions, grayscale_intensity, 'k-', label='Grayscale', linewidth=2)
            
            # Mark key points
            if is_exit:
                ax2.axvline(x=pixel_b_rel, color='orange', linestyle='--', linewidth=2)
                ax2.axvline(x=pixel_a_rel, color='purple', linestyle='--', linewidth=2)
            else:
                ax2.axvline(x=pixel_b_rel, color='black', linestyle='--', linewidth=2)
                ax2.axvline(x=pixel_a_rel, color='purple', linestyle='--', linewidth=2)
            
            # Annotate with colors
            color_b = transition_info['color_b']
            color_a = transition_info['color_a']
            
            if is_exit:
                ax2.text(pixel_b_rel, transition_info['intensity_b'], 
                        f'Last inside:\n{tuple(color_b)}', 
                        ha='right', va='bottom', fontsize=8, 
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="orange", alpha=0.8))
                ax2.text(pixel_a_rel, transition_info['intensity_a'], 
                        f'First outside:\n{tuple(color_a)}', 
                        ha='left', va='bottom', fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="purple", alpha=0.8))
            else:
                ax2.text(pixel_b_rel, transition_info['intensity_b'], 
                        f'Last outside:\n{tuple(color_b)}', 
                        ha='right', va='bottom', fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.8))
                ax2.text(pixel_a_rel, transition_info['intensity_a'], 
                        f'First inside:\n{tuple(color_a)}', 
                        ha='left', va='bottom', fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="purple", alpha=0.8))
            
            ax2.axvspan(line_start_rel, line_end_rel, alpha=0.2, color='red')
            ax2.set_xlabel('Pixel Position')
            ax2.set_ylabel('Grayscale Intensity')
            ax2.set_title(f'Grayscale - Δ={abs(transition_info["intensity_a"] - transition_info["intensity_b"]):.1f}')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

    def print_all_transitions(self, qualified_transitions):
        """
        Print all found transitions with their before/after colors.
        """
        print(f"\n=== ALL FOUND TRANSITIONS ({len(qualified_transitions)} total) ===")
        
        for idx, (direction, (line_pos, line_start, line_end, transition_info, group_id)) in enumerate(qualified_transitions):
            color_b = transition_info['color_b']
            color_a = transition_info['color_a']
            intensity_diff = abs(transition_info['intensity_a'] - transition_info['intensity_b'])
            
            print(f"{idx+1:2d}. {direction:6s} {line_pos:4d} (group {group_id}): "
                f"Before RGB{tuple(color_b)} -> After RGB{tuple(color_a)} "
                f"(Δ={intensity_diff:.1f})")


    def plot_qualified_transitions(self, qualified_rows):
        """
        Plot the intensity graphs for the qualified rows.
        """
        num_rows = len(qualified_rows)
        fig, axes = plt.subplots(num_rows, 2, figsize=(15, 4 * num_rows))
        
        if num_rows == 1:
            axes = [axes]  # Make it iterable
        
        for idx, (row_y, user_start_x, user_end_x, transition_info, group_id) in enumerate(qualified_rows):
            # Get cropped row data
            crop_start = transition_info['crop_start']
            crop_end = transition_info['crop_end']
            cropped_row = self.original_frame[row_y, crop_start:crop_end]
            
            # Convert absolute positions to relative positions within crop
            user_start_rel = user_start_x - crop_start
            user_end_rel = user_end_x - crop_start
            pixel_b_rel = transition_info['pixel_b_x'] - crop_start
            pixel_a_rel = transition_info['pixel_a_x'] - crop_start
            
            x_positions = np.arange(len(cropped_row))
            
            # Plot 1: RGB intensities
            ax1 = axes[idx][0] if num_rows > 1 else axes[0]
            ax1.plot(x_positions, cropped_row[:, 0], 'r-', label='Red', linewidth=2, alpha=0.7)
            ax1.plot(x_positions, cropped_row[:, 1], 'g-', label='Green', linewidth=2, alpha=0.7)
            ax1.plot(x_positions, cropped_row[:, 2], 'b-', label='Blue', linewidth=2, alpha=0.7)
            
            # Mark key points
            ax1.axvline(x=pixel_b_rel, color='black', linestyle='--', linewidth=2, label='Pixel b (outside)')
            ax1.axvline(x=pixel_a_rel, color='purple', linestyle='--', linewidth=2, label='Pixel a (inside)')
            
            # Shade regions
            ax1.axvspan(user_start_rel, user_end_rel, alpha=0.2, color='red', label='Watermark Region')
            
            # Highlight uniform regions
            uniform_outside_start = max(0, pixel_b_rel - 5)
            uniform_inside_end = min(len(cropped_row), pixel_a_rel + 5)
            ax1.axvspan(uniform_outside_start, pixel_b_rel, alpha=0.1, color='green', label='Uniform Outside')
            ax1.axvspan(pixel_a_rel, uniform_inside_end, alpha=0.1, color='blue', label='Uniform Inside')
            
            ax1.set_xlabel('Pixel Position')
            ax1.set_ylabel('Color Intensity')
            ax1.set_title(f'Row {row_y}, Group {group_id}\nRGB Intensities (Δ={abs(transition_info["intensity_a"] - transition_info["intensity_b"]):.1f})')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot 2: Grayscale intensity with detailed analysis
            ax2 = axes[idx][1] if num_rows > 1 else axes[1]
            grayscale_intensity = np.mean(cropped_row, axis=1)
            ax2.plot(x_positions, grayscale_intensity, 'k-', label='Grayscale', linewidth=2)
            
            # Mark key points with values
            ax2.axvline(x=pixel_b_rel, color='black', linestyle='--', linewidth=2)
            ax2.axvline(x=pixel_a_rel, color='purple', linestyle='--', linewidth=2)
            
            # Annotate intensity values
            ax2.text(pixel_b_rel, transition_info['intensity_b'], f'{transition_info["intensity_b"]:.1f}', 
                    ha='right', va='bottom', fontweight='bold')
            ax2.text(pixel_a_rel, transition_info['intensity_a'], f'{transition_info["intensity_a"]:.1f}', 
                    ha='left', va='bottom', fontweight='bold')
            
            # Shade regions
            ax2.axvspan(user_start_rel, user_end_rel, alpha=0.2, color='red')
            ax2.axvspan(uniform_outside_start, pixel_b_rel, alpha=0.1, color='green')
            ax2.axvspan(pixel_a_rel, uniform_inside_end, alpha=0.1, color='blue')
            
            ax2.set_xlabel('Pixel Position')
            ax2.set_ylabel('Grayscale Intensity')
            ax2.set_title(f'Grayscale Analysis\nOutside std: {np.std(transition_info["outside_intensities"]):.2f}, Inside std: {np.std(transition_info["inside_intensities"]):.2f}')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print summary
        print(f"\n=== SHARP TRANSITION ANALYSIS ===")
        print(f"Found {len(qualified_rows)} rows with sharp transitions:")
        for idx, (row_y, user_start_x, user_end_x, transition_info, group_id) in enumerate(qualified_rows):
            print(f"Row {idx+1}: y={row_y}, group={group_id}, "
                f"intensity_b={transition_info['intensity_b']:.1f}, "
                f"intensity_a={transition_info['intensity_a']:.1f}, "
                f"difference={abs(transition_info['intensity_a'] - transition_info['intensity_b']):.1f}")