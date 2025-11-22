import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

class HeatmapGenerator:
    """
    Generate movement heatmaps from player position data
    """
    def __init__(self, frame_width, frame_height, resolution=50):
        """
        Args:
            frame_width: Video frame width
            frame_height: Video frame height
            resolution: Grid resolution for heatmap
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.resolution = resolution
        
        # Create grid
        self.grid_width = frame_width // resolution
        self.grid_height = frame_height // resolution
        
        self.heatmap_data = np.zeros((self.grid_height, self.grid_width))
    
    def add_positions(self, positions):
        """Add position data to heatmap"""
        for pos in positions:
            if pos is None:
                continue
            
            x, y = pos
            
            # Convert to grid coordinates
            grid_x = int(x / self.resolution)
            grid_y = int(y / self.resolution)
            
            # Bounds checking
            if 0 <= grid_x < self.grid_width and 0 <= grid_y < self.grid_height:
                self.heatmap_data[grid_y, grid_x] += 1
    
    def generate_heatmap(self, background_frame=None, sigma=2.0, colormap=cv2.COLORMAP_JET):
        """
        Generate heatmap visualization
        
        Args:
            background_frame: Background image (court image)
            sigma: Gaussian blur sigma for smoothing
            colormap: OpenCV colormap
        
        Returns:
            Heatmap image
        """
        # Smooth heatmap with Gaussian filter
        smoothed = gaussian_filter(self.heatmap_data, sigma=sigma)
        
        # Normalize to 0-255
        if smoothed.max() > 0:
            normalized = (smoothed / smoothed.max() * 255).astype(np.uint8)
        else:
            normalized = smoothed.astype(np.uint8)
        
        # Resize to original frame size
        heatmap_resized = cv2.resize(normalized, (self.frame_width, self.frame_height), 
                                     interpolation=cv2.INTER_LINEAR)
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_resized, colormap)
        
        # Overlay on background if provided
        if background_frame is not None:
            # Make heatmap semi-transparent
            alpha = 0.6
            output = cv2.addWeighted(background_frame, 1 - alpha, heatmap_colored, alpha, 0)
            return output
        
        return heatmap_colored
    
    def reset(self):
        """Reset heatmap data"""
        self.heatmap_data = np.zeros((self.grid_height, self.grid_width))
    
    def save_heatmap(self, output_path, background_frame=None):
        """Save heatmap to file"""
        heatmap = self.generate_heatmap(background_frame)
        cv2.imwrite(output_path, heatmap)
        print(f"✅ Heatmap saved: {output_path}")