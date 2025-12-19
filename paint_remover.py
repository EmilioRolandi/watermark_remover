import cv2
import numpy as np
import pyautogui
import matplotlib.pyplot as plt
import time
import mmap
import struct
import subprocess
import intersection
import tkinter as tk
from tkinter import filedialog
import os
from transition_detection import WatermarkAnalyzerMixin

def select_file():
    root = tk.Tk()
    root.withdraw()  # Hide the main Tk window

    # Force focus / bring dialog to front
    root.lift()
    root.attributes('-topmost', True)
    root.after(100, lambda: root.attributes('-topmost', False))
    root.focus_force()

    initial_dir = os.getcwd()

    file_path = filedialog.askopenfilename(
        initialdir=initial_dir,
        parent=root
    )

    root.destroy()
    return file_path

screen_width, screen_height = pyautogui.size()

dim = open("dimensions.mmap", "wb")
dim.write(b'\x00' * 8)  # preallocate 8 bytes
dim.close()


def read_frame_from_shared_memory(width, height):
    """Reads an RGB image from image.mmap into a NumPy array."""
    frame_size = width * height * 3

    # Open the shared memory file
    with open("image.mmap", "r+b") as f:
        mm = mmap.mmap(f.fileno(), frame_size, access=mmap.ACCESS_READ)

        # Read raw bytes → NumPy array (zero-copy into Python memory)
        data = mm[:]  # get full buffer

        # Convert to numpy array
        image = np.frombuffer(data, dtype=np.uint8)
        image = image.reshape((height, width, 3))  # RGB

        mm.close()

    return image

def write_frame_to_shared_memory(image, width, height):
    # 1) Write dimensions

    # 2) Write image pixels (fast, zero-copy)
        #start_write = time.time()
        image = image.astype(np.uint8)
        comm_image = open("image.mmap", "r+b")
        mm = mmap.mmap(comm_image.fileno(), width * height * 3)

        # Copy entire frame into mmap in one operation
        mm[:] = image.tobytes()   # <— FAST (no loops)
        mm.flush()
        mm.close()
        comm_image.close()
        #end_write = time.time()
        #print(f"Frame written to shared memory in {end_write - start_write:.4f} seconds")

def write_mask_to_shared_memory(image, width, height):
    # 1) Write dimensions

    # 2) Write image pixels (fast, zero-copy)
        start_write = time.time()
        image = image.astype(np.uint8)
        mask_image = open("mask.mmap", "r+b")
        mm = mmap.mmap(mask_image.fileno(), width * height)

        # Copy entire frame into mmap in one operation
        mm[:] = image.tobytes()   # <— FAST (no loops)
        mm.flush()
        mm.close()
        mask_image.close()
        end_write = time.time()
        print(f"Frame written to shared memory in {end_write - start_write:.4f} seconds")

        
def srgb_to_linear(img):
    """Convert sRGB image to linear RGB"""
    # Normalize to 0-1
    img_normalized = img.astype(np.float32) / 255.0
    
    # Apply sRGB inverse transfer function
    linear = np.where(
        img_normalized <= 0.04045,
        img_normalized / 12.92,
        np.power((img_normalized + 0.055) / 1.055, 2.4)
    )
    
    # Scale back to 0-255
    return (linear * 255.0).astype(np.float32)


class EdgeDetectionPainter(WatermarkAnalyzerMixin):
    def __init__(self):
        #self.transitions_horizontal = []
        #self.transitions_
        self.removing = False
        self.brush_size = 2
        self.watermark_pixels = None
        self.video_path = select_file()
        self.original_frame = None
        self.edge_frame = None
        self.current_frame = None
        self.drawing = False
        self.fill_color = 255  # White for filling on black background
        self.user_color =  (235,206,135)
        self.tolerance = 10  # Tolerance for edge detection similarity
        self.limit_fill = 800
        self.last_frame = None
        self.history = []  # Stack to store frame history
        self.mask_history = []
        self.max_history = 50  # Limit history size
        self.zoom_level = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.scale = 1

    def process_video_remove_watermark(self):
        """
        Process entire video frame by frame, applying watermark removal.
        Writes output to new_video.mp4 without keeping all frames in RAM.
        """
        # Open input video
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {self.video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video: {total_frames} frames at {fps} FPS, {width}x{height}")
        
        # Define codec and create VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # or 'avc1' for H.264
        out_path = "new_video"
        counter = 1
        while os.path.exists(out_path +str(counter) + ".mp4"):
            counter += 1
        out = cv2.VideoWriter(out_path +str(counter) + ".mp4", fourcc, fps, (width, height))
        
        if not out.isOpened():
            print("Error: Could not create output video writer")
            cap.release()
            return
        
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break  # End of video
                
                frame_count += 1
                
                # Convert BGR to RGB for processing
                self.original_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.original_frame_color = frame.copy()
                
                # Apply watermark removal (make sure visualization is commented out)
                reconstructed_rgb = self.remove_watermark_photo(self.alpha, self.color)
                
                # Convert back to BGR for video writing
                reconstructed_bgr = cv2.cvtColor(reconstructed_rgb, cv2.COLOR_RGB2BGR)
                
                # Write frame to output video
                out.write(reconstructed_bgr)
                
                # Progress indicator
                if frame_count % 30 == 0:  # Print every 30 frames
                    progress = (frame_count / total_frames) * 100
                    print(f"Processed {frame_count}/{total_frames} frames ({progress:.1f}%)")
                
                # Frame is written, memory will be freed automatically when variables go out of scope
                
        except Exception as e:
            print(f"Error processing frame {frame_count}: {e}")
            
        finally:
            # Release everything
            cap.release()
            out.release()
            print(f"\nVideo processing complete! Output saved to" + f" {out_path +str(counter) + '.mp4'}")
            print(f"Total frames processed: {frame_count}")

    def show_and_pick(self):
        """
        Show each watermark-removed image one by one.
        Press 'a' to accept, 'r' to reject.
        Returns the accepted image, or None if none accepted.
        """

        for alpha, color in zip(self.alphas, self.colors):
            # Apply watermark removal
            img = self.remove_watermark_photo(alpha, color)
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            # Display the image
            while True:
                cv2.imshow("Image Review (a = accept, r = reject) (color = "+str(color)+") (alpha = "+str(alpha)+")", img_bgr)
                key = cv2.waitKey(0) & 0xFF

                if key == ord('a'):   # ACCEPT
                    cv2.destroyAllWindows()

                    return color, alpha

                elif key == ord('r'): # REJECT and move to next
                    cv2.destroyAllWindows()
                    break

                # Ignore other keys
                print("Press 'a' to accept or 'r' to reject.")

        # If loop finishes with no accepted image
        return False, False

    def remove_watermark_photo(self, alpha, watermark_color):
        """
        Remove watermark and display with interactive pixel analysis.
        Click on a pixel to see intensity profiles horizontally and vertically.
        """
            
            # Create a copy of the original frame to work with
        reconstructed = self.original_frame.copy().astype(np.float32)
            
            # Find pixels that match user_color in current_frame
        mask = np.all(self.watermark_pixels == self.user_color, axis=-1)
            
            # Get the observed colors at watermark positions
        observed = self.original_frame[mask].astype(np.float32)
            
            # Apply watermark removal formula
        watermark_color_array =  np.array(watermark_color).reshape(1, 1, 3)
        original_colors = (observed - alpha * watermark_color_array) / (1 - alpha)
        original_colors = np.clip(original_colors, 0, 255)
            
            # Put the reconstructed colors back
        reconstructed[mask] = original_colors
            
            # Smooth border artifacts
        reconstructed = self.smooth_border_jump_in_c(reconstructed, mask)

            # Convert back to uint8
        reconstructed = reconstructed.astype(np.uint8)
            
            # Display side by side comparison
        original_bgr = cv2.cvtColor(self.original_frame, cv2.COLOR_RGB2BGR)
        reconstructed_bgr = cv2.cvtColor(reconstructed, cv2.COLOR_RGB2BGR)
            
        #comparison = np.hstack([original_bgr, reconstructed_bgr])
            
            # Store reconstructed for mouse callback
        self.reconstructed_for_analysis = reconstructed
        self.original_for_analysis = self.original_frame
        self.comparison_width = original_bgr.shape[1]  # Width of left side
            
            # Set up mouse callback
        """    
        cv2.namedWindow('Watermark Removal: Original (left) | Reconstructed (right)'+str(counter))
        cv2.setMouseCallback('Watermark Removal: Original (left) | Reconstructed (right)'+str(counter), 
                                self.mouse_callback_analyze_pixel)
            
        cv2.imshow('Watermark Removal: Original (left) | Reconstructed (right)'+str(counter), comparison)
        cv2.waitKey(0)
        cv2.destroyAllWindows()"""
            
        return reconstructed
    
    def mouse_callback_analyze_pixel(self, event, x, y, flags, param):
        """
        Mouse callback to analyze pixel intensity when clicked on reconstructed image.
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            # Check if click is on the right side (reconstructed image)
            if x >= self.comparison_width:
                # Adjust x coordinate to be relative to reconstructed image
                pixel_x = x - self.comparison_width
                pixel_y = y
                
                height, width = self.reconstructed_for_analysis.shape[:2]
                
                # Make sure click is within bounds
                if 0 <= pixel_x < width and 0 <= pixel_y < height:
                    self.plot_pixel_intensity_profile(pixel_x, pixel_y)
                else:
                    print(f"Click outside image bounds: ({pixel_x}, {pixel_y})")
            else:
                print("Click on the reconstructed image (right side) to analyze")

    def plot_pixel_intensity_profile(self, pixel_x, pixel_y):
        """
        Plot intensity profiles 10 pixels left/right and up/down from clicked pixel.
        Shows watermark borders as vertical bars.
        """
        height, width = self.reconstructed_for_analysis.shape[:2]
        
        # Get horizontal profile (10 left, clicked pixel, 10 right)
        x_start = max(0, pixel_x - 10)
        x_end = min(width, pixel_x + 11)
        horizontal_pixels = self.reconstructed_for_analysis[pixel_y, x_start:x_end, :]
        horizontal_intensities = np.mean(horizontal_pixels, axis=1)  # Grayscale intensity
        
        # Get vertical profile (10 up, clicked pixel, 10 down)
        y_start = max(0, pixel_y - 10)
        y_end = min(height, pixel_y + 11)
        vertical_pixels = self.reconstructed_for_analysis[y_start:y_end, pixel_x, :]
        vertical_intensities = np.mean(vertical_pixels, axis=1)  # Grayscale intensity
        print(self.detect_jump_pattern(horizontal_intensities, variation=5))
        print(self.detect_jump_pattern(vertical_intensities,variation=5))
        
        # Detect watermark borders in horizontal direction
        horizontal_borders = []
        for x in range(x_start, x_end - 1):
            current_is_watermark = np.array_equal(self.current_frame[pixel_y, x], self.user_color)
            next_is_watermark = np.array_equal(self.current_frame[pixel_y, x + 1], self.user_color)
            if current_is_watermark != next_is_watermark:
                horizontal_borders.append(x + 0.5)
        
        # Detect watermark borders in vertical direction
        vertical_borders = []
        for y in range(y_start, y_end - 1):
            current_is_watermark = np.array_equal(self.current_frame[y, pixel_x], self.user_color)
            next_is_watermark = np.array_equal(self.current_frame[y + 1, pixel_x], self.user_color)
            if current_is_watermark != next_is_watermark:
                vertical_borders.append(y + 0.5)
        
        # Create plots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Horizontal profile
        x_positions = np.arange(x_start, x_end)
        center_x = pixel_x
        ax1.plot(x_positions, horizontal_intensities, 'bo-', linewidth=2, markersize=6)
        ax1.axvline(x=center_x, color='red', linestyle='--', linewidth=2, label='Clicked pixel')
        
        # Add watermark borders
        for border_x in horizontal_borders:
            ax1.axvline(x=border_x, color='orange', linestyle='-', linewidth=2, alpha=0.7)
        if horizontal_borders:
            ax1.axvline(x=horizontal_borders[0], color='orange', linestyle='-', 
                    linewidth=2, alpha=0.7, label='Watermark border')
        
        ax1.set_xlabel('X position (pixels)')
        ax1.set_ylabel('Intensity (grayscale)')
        ax1.set_title(f'Horizontal intensity profile at ({pixel_x}, {pixel_y})')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Add intensity values as text
        for i, (x_pos, intensity) in enumerate(zip(x_positions, horizontal_intensities)):
            if i % 2 == 0:  # Show every other value to avoid clutter
                ax1.text(x_pos, intensity + 5, f"{intensity:.0f}", 
                        ha='center', fontsize=8, alpha=0.7)
        
        # Vertical profile
        y_positions = np.arange(y_start, y_end)
        center_y = pixel_y
        ax2.plot(y_positions, vertical_intensities, 'go-', linewidth=2, markersize=6)
        ax2.axvline(x=center_y, color='red', linestyle='--', linewidth=2, label='Clicked pixel')
        
        # Add watermark borders
        for border_y in vertical_borders:
            ax2.axvline(x=border_y, color='orange', linestyle='-', linewidth=2, alpha=0.7)
        if vertical_borders:
            ax2.axvline(x=vertical_borders[0], color='orange', linestyle='-', 
                    linewidth=2, alpha=0.7, label='Watermark border')
        
        ax2.set_xlabel('Y position (pixels)')
        ax2.set_ylabel('Intensity (grayscale)')
        ax2.set_title(f'Vertical intensity profile at ({pixel_x}, {pixel_y})')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Add intensity values as text
        for i, (y_pos, intensity) in enumerate(zip(y_positions, vertical_intensities)):
            if i % 2 == 0:  # Show every other value to avoid clutter
                ax2.text(y_pos, intensity + 5, f"{intensity:.0f}", 
                        ha='center', fontsize=8, alpha=0.7)
        
        plt.tight_layout()
        plt.show()
        
        print(f"Analyzed pixel at ({pixel_x}, {pixel_y})")
        print(f"Horizontal intensity range: {horizontal_intensities.min():.1f} - {horizontal_intensities.max():.1f}")
        print(f"Vertical intensity range: {vertical_intensities.min():.1f} - {vertical_intensities.max():.1f}")
        print(f"Watermark borders - Horizontal: {len(horizontal_borders)}, Vertical: {len(vertical_borders)}")

    def smooth_border_jumps(self, image, mask):
        """
        Detect and smooth jump patterns at watermark borders.
        Pattern: baseline -> spike -> return
        Processes both horizontal (rows) and vertical (columns).
        """
        height, width = mask.shape
        result = image.copy()
        
        # Process each row (horizontal)
        for row in range(height):
            row_mask = mask[row, :]
            
            # Find transitions
            transitions = []
            for col in range(1, width):
                if row_mask[col] != row_mask[col-1]:
                    transitions.append(col)
            
            # For each transition, check 4 pixels before and 4 after
            for trans_col in transitions:
                start_col = trans_col - 4
                end_col = trans_col + 4
                
                if start_col < 0 or end_col >= width:
                    continue
                
                # Get 8 pixels around transition
                pixels = result[row, start_col:end_col, :]
                intensities = np.mean(pixels, axis=1)
                
                # Detect jump pattern
                jump_indices = self.detect_jump_pattern(intensities)
                
                if jump_indices is not None:
                    baseline_idx, jump_start, jump_end, return_idx = jump_indices
                    
                    baseline_color = pixels[baseline_idx]
                    return_color = pixels[return_idx]
                    
                    # Smooth the jump region
                    num_jump_pixels = jump_end - jump_start + 1
                    for i, pixel_idx in enumerate(range(jump_start, jump_end + 1)):
                        weight_return = (i + 1) / (num_jump_pixels + 1)
                        weight_baseline = 1 - weight_return
                        
                        smoothed_color = weight_baseline * baseline_color + weight_return * return_color
                        
                        actual_col = start_col + pixel_idx
                        result[row, actual_col, :] = smoothed_color
        
        # Process each column (vertical)
        for col in range(width):
            col_mask = mask[:, col]
            
            # Find transitions
            transitions = []
            for row in range(1, height):
                if col_mask[row] != col_mask[row-1]:
                    transitions.append(row)
            
            # For each transition, check 4 pixels before and 4 after
            for trans_row in transitions:
                start_row = trans_row - 4
                end_row = trans_row + 4
                
                if start_row < 0 or end_row >= height:
                    continue
                
                # Get 8 pixels around transition
                pixels = result[start_row:end_row, col, :]
                intensities = np.mean(pixels, axis=1)
                
                # Detect jump pattern
                jump_indices = self.detect_jump_pattern(intensities)
                
                if jump_indices is not None:
                    baseline_idx, jump_start, jump_end, return_idx = jump_indices
                    
                    baseline_color = pixels[baseline_idx]
                    return_color = pixels[return_idx]
                    
                    # Smooth the jump region
                    num_jump_pixels = jump_end - jump_start + 1
                    for i, pixel_idx in enumerate(range(jump_start, jump_end + 1)):
                        weight_return = (i + 1) / (num_jump_pixels + 1)
                        weight_baseline = 1 - weight_return
                        
                        smoothed_color = weight_baseline * baseline_color + weight_return * return_color
                        
                        actual_row = start_row + pixel_idx
                        result[actual_row, col, :] = smoothed_color
        
        return result

    def smooth_border_jump_in_c(self, image, mask):
        """
        Detect and smooth jump patterns at watermark borders with visualization.
        Pattern: baseline -> spike -> return
        Processes both horizontal (rows) and vertical (columns).
        """
        height, width = mask.shape
        dim = open("dimensions.mmap", "r+b")
        mm = mmap.mmap(dim.fileno(), 8)
        mm[0:4] = struct.pack('i', width)   # first 4 bytes = width
        mm[4:8] = struct.pack('i', height)  # next 4 bytes = height
        mm.flush()
        mm.close()
        dim.close()
        write_frame_to_shared_memory(image, width, height)
        subprocess.run(["read_mmap_windows.exe"])

        return read_frame_from_shared_memory(width, height)


    def plot_border_transitions(self, visualizations):
        """
        Plot intensity and RGB values around border transitions.
        """
        for idx, viz in enumerate(visualizations):
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
            
            n_pixels = len(viz['intensities'])
            x = np.arange(n_pixels)
            border_pos = viz['border_offset']
            
            # Title
            jump_status = "JUMP DETECTED" if viz['is_jump'] else "No jump"
            if viz['type'] == 'horizontal':
                title = f"Horizontal border at row {viz['row']}, col {viz['trans_col']} - {jump_status}"
            else:
                title = f"Vertical border at col {viz['col']}, row {viz['trans_row']} - {jump_status}"
            
            fig.suptitle(title, fontsize=14, fontweight='bold')
            
            # Plot 1: Intensity
            ax1.plot(x, viz['intensities'], 'ko-', linewidth=2, markersize=6, label='Intensity')
            ax1.axvline(x=border_pos, color='red', linestyle='--', linewidth=2, label='Border')
            ax1.set_xlabel('Pixel position')
            ax1.set_ylabel('Intensity (grayscale)')
            ax1.set_title('Intensity values')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # Add intensity values as text
            for i in range(0, n_pixels, 2):  # Show every 2nd value to avoid clutter
                ax1.text(i, viz['intensities'][i] + 5, f"{viz['intensities'][i]:.0f}", 
                        ha='center', fontsize=8, alpha=0.7)
            
            # Plot 2: RGB values
            r_values = viz['pixels'][:, 0]
            g_values = viz['pixels'][:, 1]
            b_values = viz['pixels'][:, 2]
            
            ax2.plot(x, r_values, 'r-o', linewidth=2, markersize=4, label='Red', alpha=0.7)
            ax2.plot(x, g_values, 'g-o', linewidth=2, markersize=4, label='Green', alpha=0.7)
            ax2.plot(x, b_values, 'b-o', linewidth=2, markersize=4, label='Blue', alpha=0.7)
            ax2.axvline(x=border_pos, color='red', linestyle='--', linewidth=2, label='Border')
            ax2.set_xlabel('Pixel position')
            ax2.set_ylabel('RGB values')
            ax2.set_title('RGB channel values')
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            
            plt.tight_layout()
            plt.show()

    def detect_jump_pattern(self, intensities, variation):
        """
        Detect pattern: [flat baseline (3+)] -> [spike/dip (≤8)] -> [flat return (3+)]
        
        Baseline: 3 consecutive pixels differing by ≤4
        Spike/Dip: ≤8 pixels where first differs by >10 from baseline, 
                and at least one differs by ≥20 from baseline
        Return: First pixel is ~20 away from peak (opposite direction from baseline),
                followed by 3 pixels each differing by ≤4 from next
        
        Returns: (baseline_last_idx, jump_start_idx, jump_end_idx, return_first_idx) or None
        """
        n = len(intensities)
        
        # Need at least: 3 baseline + 1 spike + 3 return = 7 pixels minimum
        if n < 7:
            return None
        
        # Look for flat baseline (3 consecutive pixels differing by ≤4)
        for baseline_start in range(n - 6):  # Need room for baseline + spike + return
            # Check if we have 3 consecutive flat pixels
            is_flat_baseline = True
            max_intensity = 0
            for i in range(baseline_start, baseline_start + 2):
                if abs(intensities[i + 1] - intensities[i]) > variation:
                    is_flat_baseline = False
                    break
                max_intensity = max(abs(intensities[i + 1] - intensities[i]), max_intensity)
            
            if not is_flat_baseline: #or abs(intensities[baseline_start + 3]-intensities[baseline_start + 2])<max(max_intensity,8):
                continue
            
            baseline_end = baseline_start + 2  # Last pixel of 3-pixel baseline
            baseline_value = intensities[baseline_end]
            
            # Look for spike/dip (≤8 pixels)
            for spike_length in range(1, 9):
                spike_start = baseline_end + 1
                spike_end = spike_start + spike_length - 1
                
                if spike_end >= n - 3:  # Need room for 3 return pixels
                    continue
                
                
                # Check if at least one pixel in spike differs by ≥20 from baseline
                spike_pixels = intensities[spike_start:spike_end + 1]
                has_peak = any(abs(pixel - baseline_value) >= max(max_intensity*8,20) for pixel in spike_pixels)
                
                if not has_peak:
                    continue
                
                # Find the peak (max deviation from baseline)
                peak_value = max(spike_pixels, key=lambda x: abs(x - baseline_value))
                peak_deviation = peak_value - baseline_value  # Positive for upward, negative for downward
                
                # Check return: first pixel after spike
                return_start = spike_end + 1
                if return_start + 2 >= n:  # Need 3 pixels for return
                    continue
                
                return_first_value = intensities[return_start]
                
                # Return should be ~20 away from peak in opposite direction
                # If baseline was lower than peak (upward spike), return should be lower than peak
                # If baseline was higher than peak (downward dip), return should be higher than peak
                #expected_return_deviation = -peak_deviation  # Opposite direction
                #actual_return_deviation = return_first_value - peak_value
                
                # Check if return is going back (opposite direction from baseline->peak)
                # Allow some tolerance


                
                # Check that return value is roughly 20 away from peak
                if abs (return_first_value-peak_value) < max(max_intensity*8,20):
                    continue

                if (baseline_value < peak_value < return_first_value):
                    continue 
                if (baseline_value > peak_value > return_first_value):
                    continue
                
                # Check if return has 3 consecutive flat pixels (each differing by ≤4)
                is_flat_return = True
                for i in range(return_start, min(return_start + 2, n - 1)):
                    if abs(intensities[i + 1] - intensities[i]) > variation:#max(max_intensity*5,20):
                        is_flat_return = False
                        break 
                """if abs(intensities[return_start]-intensities[return_start-1])<max(max_intensity,8):
                    continue"""
                
                if not is_flat_return:
                    continue
                
                # Found a valid pattern!
                # Return indices for smoothing: last baseline pixel and first return pixel
                return (baseline_end, spike_start, spike_end, return_start)
        
        return None
    

    def update_watermark_pixels(self):
        """
        Create an image where pixels that match the user_color in current_frame
        are set to user_color, and all other pixels are black.
        """
        # Mask of where user_color exists in current_frame
        mask = np.all(self.current_frame == self.user_color, axis=-1)

        # Create a black image of same size
        wm = np.zeros_like(self.current_frame)

        # Fill only masked pixels with user_color
        wm[mask] = self.user_color  # BGR or RGB depending on your frame

        self.watermark_pixels = wm

    def visualize_mark(self, tint_strength=0.3):

        user_color_mask = np.all(self.watermark_pixels == self.user_color, axis=-1)
        
        display_image = self.original_frame.astype(np.float32).copy()
        
        # Convert user_color from BGR to RGB since original_frame is RGB
        user_color_rgb = self.user_color[::-1]
        user_color_array = np.array(user_color_rgb, dtype=np.float32)
        
        display_image[user_color_mask] = (
            (1 - tint_strength) * display_image[user_color_mask] +
            tint_strength * user_color_array
        )
        
        display_image = np.clip(display_image, 0, 255).astype(np.uint8)
        
        # Convert back to BGR for cv2.imshow()
        self.current_frame = cv2.cvtColor(display_image, cv2.COLOR_RGB2BGR)

    def expand_user_color(self, iterations=1):
        """
        Expands all pixels of self.user_color in self.last_frame to their neighbors.
        
        Args:
            iterations: Number of dilation iterations.
        """
        print("skyblue")
        # Convert the frame to a mask where pixels matching self.user_color are white
        mask = cv2.inRange(self.current_frame, np.array(self.user_color), np.array(self.user_color))

        # Create a kernel for 8-connected neighbors
        kernel = np.ones((3, 3), np.uint8)

        # Dilate the mask to expand the color
        expanded_mask = cv2.dilate(mask, kernel, iterations=iterations)

        # Create an output frame filled with the original frame
        output_frame = self.current_frame.copy()

        # Set the pixels in the expanded area to self.user_color
        output_frame[expanded_mask > 0] = self.user_color

        self.current_frame=output_frame

    def save_state(self):
        """Save current frame state to history"""
        self.history.append(self.current_frame.copy())
        if self.watermark_pixels is not None:
            self.mask_history.append(self.watermark_pixels.copy())
        if len(self.history) > self.max_history:
            self.history.pop(0)  # Remove oldest state
        if len(self.mask_history) > self.max_history:
            self.mask_history.pop(0)

    def undo(self):
        """Restore previous frame state"""
        if self.history:
            self.current_frame = self.history.pop()
        if self.mask_history:
            self.watermark_pixels = self.mask_history.pop()
            #print("Undo performed")


        
    def get_first_frame(self):
        """Extract the first frame from the video and detect edges"""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"Error: Could not open video file {self.video_path}")
            return False
            
        ret, frame = cap.read()
        if ret:
            self.original_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.original_frame_color = frame.copy()
            # Convert to grayscale for edge detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Apply edge detection - you can experiment with these parameters
            edges = cv2.Canny(gray, threshold1=self.edge_threshold1, threshold2=self.edge_threshold2)

            # Create black background with white edges
            self.edge_frame = np.zeros_like(gray)
            self.edge_frame[edges > 0] = 255

            kernel = np.ones((3, 3), np.uint8)  # 3x3 kernel for 8-connected neighbors
            expanded_frame = cv2.dilate(self.edge_frame, kernel, iterations=1)

            # Convert to BGR (3 channels) while keeping black/white colors
            self.current_frame = cv2.cvtColor(expanded_frame, cv2.COLOR_GRAY2BGR)

            cap.release()
            return ret
    
    def rgb_distance(self, color1, color2):
        """Calculate distance between two colors"""
        if isinstance(color1, (list, tuple, np.ndarray)) and len(color1) > 1:
            return np.sqrt(sum((int(c1) - int(c2)) ** 2 for c1, c2 in zip(color1, color2)))
        else:
            return abs(float(color1) - float(color2))

    def flood_fill_watermark(self, x, y, drawing):
        """Perform flood fill toggle starting from (x, y)"""
       # print("watermark flood fill", x,y)
        if self.current_frame is None or self.original_frame is None:
            return
        
        self.last_frame = self.current_frame.copy()
        
            # Remove from watermark
        for new_y in range(-self.brush_size, self.brush_size + 1):
                for new_x in range(-self.brush_size, self.brush_size + 1):
                        yy = y + new_y
                        xx = x + new_x
                        if 0 <= yy < self.watermark_pixels.shape[0] and 0 <= xx < self.watermark_pixels.shape[1]:
                            if drawing:
                                self.watermark_pixels[yy, xx] = self.user_color
                            else:
                                self.watermark_pixels[yy, xx] = [0, 0, 0]


        self.visualize_mark()
    
    def flood_fill(self, x, y):
        """Perform flood fill with tolerance starting from (x, y)"""
        if self.current_frame is None:
            return
            
        # Get the target value at the clicked position
        target_val = (self.current_frame[y, x]).copy()
        self.last_frame = (self.current_frame).copy()
        
        # Create a mask for visited pixels
        height, width = self.current_frame.shape[:2]
        visited = np.zeros((height, width), dtype=np.uint8)
        
        # Use a queue for BFS
        queue = [(x, y)]
        visited[y, x] = 1

        painted = 0
        
        while queue:
            current_x, current_y = queue.pop(0)
            
            self.current_frame[current_y, current_x] = self.user_color
            
            # Check all 4-connected neighbors
            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = current_x + dx, current_y + dy
                # Check bounds
                if 0 <= nx < width and 0 <= ny < height:
                    # Check if not visited and value is within tolerance
                    if not visited[ny, nx]:
                        neighbor_val = self.current_frame[ny, nx]
                        if self.rgb_distance(target_val, neighbor_val) <= self.tolerance:
                            visited[ny, nx] = 1
                            queue.append((nx, ny))
                            painted+= 1
                            if painted>self.limit_fill:
                                break
            if painted>self.limit_fill:
                break
    
    def mouse_callback(self, event, x, y, flags, param): 
        """Handle mouse events""" 
    # Adjust mouse coordinates for zoom and pan 
        actual_x = int((x) * self.scale + self.pan_x) 
        actual_y = int((y) * self.scale + self.pan_y) 

    # Check bounds 
        height, width = self.current_frame.shape[:2] 
        
        if actual_x < 0 or actual_x >= width or actual_y < 0 or actual_y >= height: 
           # print("not_possible", actual_x,actual_y,width,height) 
            return 
        if event == cv2.EVENT_LBUTTONDOWN: 
            """
            print("scale",self.scale)
            print("pan",self.pan_x) 
            print("pan",self.pan_y) 
            print("actual",actual_x,actual_y)"""
            self.save_state() 
            self.drawing = True 
            if self.watermark_pixels is None:
                self.flood_fill(actual_x, actual_y) 
            else:
                self.flood_fill_watermark(actual_x, actual_y, True)

        elif event == cv2.EVENT_MOUSEMOVE and self.drawing: 
            if self.watermark_pixels is None:
                self.flood_fill(actual_x, actual_y) 
            else:
                self.flood_fill_watermark(actual_x, actual_y, True)
            
        elif event == cv2.EVENT_LBUTTONUP: 
            self.drawing = False 

        if event == cv2.EVENT_RBUTTONDOWN: 
            """
            print("scale",self.scale)
            print("pan",self.pan_x) 
            print("pan",self.pan_y) 
            print("actual",actual_x,actual_y) """
            self.save_state() 
            self.removing = True 
            self.flood_fill_watermark(actual_x, actual_y, False)

        elif event == cv2.EVENT_MOUSEMOVE and self.removing: 
            self.flood_fill_watermark(actual_x, actual_y, False)
            
        elif event == cv2.EVENT_RBUTTONUP: 
            self.removing = False 
        
        elif event == cv2.EVENT_MOUSEWHEEL: 
            # Zoom in/out with scroll 
            old_zoom = self.scale 
            if flags < 0: # Scroll up - zoom in 
                self.scale = min(1.0, self.scale* 1.05) 
                #print("scale",self.scale) 
            else: # Scroll down - zoom out 
                self.scale = max(0.1, self.scale/ 1.05) 
                # Adjust pan to zoom towards mouse cursor 
                current_pan = self.pan_y 
            zoom_ratio = self.scale / old_zoom 
            self.pan_x += (actual_x-self.pan_x)/zoom_ratio - (actual_x-self.pan_x)
            self.pan_y += (actual_y-self.pan_y)/zoom_ratio - (actual_y-self.pan_y)
    
    def adjust_edge_detection(self, increase=True):
        """Adjust edge detection sensitivity"""
        if self.original_frame is None:
            return
            
        gray = cv2.cvtColor(self.original_frame, cv2.COLOR_BGR2GRAY)
        
        # Adjust Canny thresholds
        if increase:
            self.edge_threshold1 = min(200, self.edge_threshold1 + 10)
            self.edge_threshold2 = min(250, self.edge_threshold2 + 10)
        else:
            self.edge_threshold1 = max(10, self.edge_threshold1 - 10)
            self.edge_threshold2 = max(50, self.edge_threshold2 - 10)
        
        # Re-detect edges with new thresholds
        edges = cv2.Canny(gray, self.edge_threshold1, self.edge_threshold2)
        self.edge_frame = np.zeros_like(gray)
        self.edge_frame[edges > 0] = 255

        kernel = np.ones((3, 3), np.uint8)  # 3x3 kernel for 8-connected neighbors
        expanded_frame = cv2.dilate(self.edge_frame, kernel, iterations=1)

        # Convert 2D edge_frame to 3D RGB
        self.current_frame = cv2.cvtColor(expanded_frame, cv2.COLOR_GRAY2BGR)

    
    def run(self):
        """Main function to run the edge detection painting application"""
        # Initialize edge detection parameters

        
        if not self.get_first_frame():
            return
            
        # Create window and set mouse callback

    # Set window to fit screen (adjust these values for your screen)

        window_name = "Edge Detection Painter - Controls: 'r'=reset, 'q'=quit, '+/-'=tolerance, 'e'=edges sensitivity"
        cv2.namedWindow(window_name)
        
        # Calculate scale to fit screen
        
        cv2.setMouseCallback(window_name, self.mouse_callback)

        
        print("Instructions:")
        print("- Click and drag to paint on edges with flood fill")
        print("- Press 'r' to reset to original edge detection")
        print("- Press '+' to increase fill tolerance")
        print("- Press '-' to decrease fill tolerance")
        print("- Press 'e' to increase edge sensitivity (more edges)")
        print("- Press 'd' to decrease edge sensitivity (fewer edges)")
        print("- Press 'q' to quit")
        print(f"Current fill tolerance: {self.tolerance}")
        print(f"Edge thresholds: {self.edge_threshold1}, {self.edge_threshold2}")
        
        while True:
            # Display the current frame with info
            orig_height, orig_width = self.current_frame.shape[:2]

            if self.scale > 0.99:
                self.scale = 1.0
                self.pan_x = 0
                self.pan_y = 0

            # Compute zoomed size of the cropped area
            # This will be the size of the window we display
            win_width, win_height = self.width, self.height  # or whatever your display window size is

            # Compute coordinates of the cropped region on the original image
            x_start = int(self.pan_x)
            y_start = int(self.pan_y)
            x_end = x_start + int(win_width*self.scale)
            y_end = y_start + int(win_height*self.scale)

            # Clamp crop to original image boundaries
            
            x_start_cropped = max(0, x_start)
            y_start_cropped = max(0, y_start)
            x_end_cropped = min(orig_width, x_end)
            y_end_cropped = min(orig_height, y_end)

            x_start_diff = x_start_cropped - x_start
            y_start_diff = y_start_cropped - y_start

            x_end_diff = x_end - x_end_cropped
            y_end_diff = y_end - y_end_cropped

            current_pan = self.pan_y

            if x_start_diff>0 and x_end_diff == 0:
                self.pan_x += x_start_diff
                x_start = 0
                x_end += x_start_diff

            elif x_start_diff==0 and x_end_diff > 0:
                self.pan_x -= x_end_diff
                x_start -= x_end_diff
                x_end -= x_end_diff

            if y_start_diff>0 and y_start_diff == 0:
                self.pan_y += y_start_diff
                y_start = 0
                y_end += y_start_diff

            elif y_start_diff==0 and y_end_diff > 0:
                self.pan_y -= y_end_diff
                y_start -= y_end_diff
                y_end -= y_end_diff

            elif y_start_diff>0 and y_end_diff > 0:
                print("Overloading")
            # Crop the original image first
            cropped_frame = self.current_frame[y_start:y_end, x_start:x_end]

            # Then resize to fit the display window
            try:
                display_frame = cv2.resize(cropped_frame, (win_width, win_height))
                #print(y_start,y_end, x_start, x_end)

                # Add information text
                cv2.putText(display_frame, f"Fill Tolerance: {self.tolerance}", 
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(display_frame, f"Edge Thresh: {self.edge_threshold1}, {self.edge_threshold2}", 
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(display_frame, "Click/drag to fill edges", 
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                cv2.imshow(window_name, display_frame)
            except:
                pass
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == 26:  # Ctrl+Z (ASCII code)
                self.undo()
            elif key == ord('r'):
                # Reset to original edge detection
                self.current_frame = self.edge_frame.copy()
            elif key == ord('+') or key == ord('='):
                # Increase tolerance
                self.tolerance = min(255, self.tolerance + 5)
                print(f"Fill tolerance increased to: {self.tolerance}")
            elif key == ord('-'):
                # Decrease tolerance
                self.tolerance = max(0, self.tolerance - 5)
                print(f"Fill tolerance decreased to: {self.tolerance}")
            elif key == ord('e'):
                # Increase edge sensitivity (more edges)
                if self.watermark_pixels is None:
                    self.adjust_edge_detection(increase=True)
                    print(f"Edge sensitivity increased: {self.edge_threshold1}, {self.edge_threshold2}")
                else: 
                    self.brush_size += 1
                    print(self.brush_size)
            elif key == ord('d'):
                # Decrease edge sensitivity (fewer edges)
                if self.watermark_pixels is None:
                    self.adjust_edge_detection(increase=False)
                    print(f"Edge sensitivity decreased: {self.edge_threshold1}, {self.edge_threshold2}")
                else:
                    self.brush_size = max(0, self.brush_size - 1)

            elif key == ord('k'):
                # Decrease edge sensitivity (fewer edges)
                self.expand_user_color(2)
                #self.visualize_mark(tint_strength=0.8)
                self.update_watermark_pixels()
                self.visualize_mark()
            elif key == ord('l'):
                transitions = self.analyze_watermark_transitions_2d()
                transitions_clean = [(trans["color_a"], trans["color_b"]) for trans in transitions]
                self.alphas, self.colors = intersection.get_candidate_alpha_and_colors(transitions_clean)
                for i in range(len(self.alphas)):
                    print(f"Alpha {i}: {self.alphas[i]:.3f}, Color: {self.colors[i]}")
                self.mask = np.all(self.watermark_pixels == self.user_color, axis=-1)
                height, width = self.mask.shape
                self.mask = self.mask.astype(np.uint8)
                write_mask_to_shared_memory(self.mask, width, height)
                # Decrease edge sensitivity (fewer edges)
                #self.smooth_border_jump_in_c()
                #self.process_video_remove_watermark()

                final_color, final_alpha = self.show_and_pick()

                if final_color == False:
                    self.alphas, self.colors = intersection.get_candidate_alpha_and_colors(transitions_clean, lower_tolerance= True, previous_colors = self.colors)
                    #for i in range(len(self.alphas)):
                        #print(f"Alpha {i}: {self.alphas[i]:.3f}, Color: {self.colors[i]}")
                    self.mask = np.all(self.watermark_pixels == self.user_color, axis=-1)
                    height, width = self.mask.shape
                    self.mask = self.mask.astype(np.uint8)
                    write_mask_to_shared_memory(self.mask, width, height)
                    final_color, final_alpha = self.show_and_pick()
                if final_color != False:
                    self.color = final_color
                    self.alpha = final_alpha
                    self.process_video_remove_watermark()
                #self.remove_watermark_photo()
        
        cv2.destroyAllWindows()

def main():
    # You can change this to your video file path  
    if not os.path.exists("read_mmap_windows.exe"):
        subprocess.run([
            "gcc",
            "read_mmap.c",
            "-o",
            "read_mmap_windows.exe"
        ], check=True)

    # Create and run the painter
    painter = EdgeDetectionPainter()
    painter.edge_threshold1 = 10
    painter.edge_threshold2 = 30
    
    if not painter.get_first_frame():
            return
    
    height, width = painter.current_frame.shape[:2]
    comm_image = open("image.mmap", "wb")
    comm_image.write(b'\x00' * height*width)  # preallocate heigh*width bytes
    comm_image.close()

    mask_image = open("mask.mmap", "wb")
    mask_image.write(b'\x00' * height*width)  # preallocate heigh*width bytes
    mask_image.close()
    target_height, target_width = screen_height-200,screen_width-200

    scale = min(target_height/height, target_width/width,1.0)
    painter.width = int(width*scale)
    painter.height = int(height*scale)
    painter.run()
    

if __name__ == "__main__":
    main()