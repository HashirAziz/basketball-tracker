import numpy as np
import json
import os

class HeightCalibrator:
    """
    Dynamic pixel-to-meter calibration for height estimation
    Uses basketball court reference and perspective projection
    """
    def __init__(self, reference_height=3.05, court_height_pixels=None, use_saved_calibration=True):
        """
        Args:
            reference_height: Real-world reference height in meters (basketball hoop = 3.05m)
            court_height_pixels: Estimated court height in pixels (auto-detected if None)
            use_saved_calibration: Load calibration from file if available
        """
        self.reference_height = reference_height
        self.court_height_pixels = court_height_pixels
        self.pixel_per_meter = None
        self.ground_y = None
        
        # Smoothing buffer for stable calibration
        self.calibration_history = []
        self.max_history = 10
        
        # Try to load saved calibration
        if use_saved_calibration:
            self.load_calibration()
    
    def auto_calibrate(self, frame_height, player_bboxes=None):
        """
        Automatically calibrate using frame dimensions and detected players
        
        Args:
            frame_height: Height of video frame in pixels
            player_bboxes: List of player bounding boxes for ground plane estimation
        """
        # Estimate ground plane from player positions
        if player_bboxes and len(player_bboxes) > 0:
            # Use bottom of player bboxes as ground reference
            ground_ys = [bbox[3] for bbox in player_bboxes]  # y2 coordinates
            self.ground_y = int(np.median(ground_ys))
        else:
            # Default: assume ground is at bottom 10% of frame
            self.ground_y = int(frame_height * 0.9)
        
        # Estimate pixel-per-meter ratio
        # Average human height ~1.8m, typical player bbox height ~180-220 pixels
        if player_bboxes and len(player_bboxes) > 0:
            avg_player_height = np.mean([bbox[3] - bbox[1] for bbox in player_bboxes])
            estimated_ppm = avg_player_height / 1.8  # pixels per meter
        else:
            # Fallback: use frame height
            estimated_ppm = frame_height / 10  # Assume frame shows ~10m vertical span
        
        # Add to history for smoothing
        self.calibration_history.append(estimated_ppm)
        if len(self.calibration_history) > self.max_history:
            self.calibration_history.pop(0)
        
        # Use smoothed calibration
        self.pixel_per_meter = np.mean(self.calibration_history)
    
    def calculate_height(self, ball_center, frame_height, player_bboxes=None):
        """
        Calculate ball height above ground in meters
        
        Args:
            ball_center: tuple (x, y) of ball center
            frame_height: Frame height in pixels
            player_bboxes: Optional list of player bboxes for calibration
        
        Returns:
            height in meters
        """
        # Auto-calibrate if not done
        if self.pixel_per_meter is None or self.ground_y is None:
            self.auto_calibrate(frame_height, player_bboxes)
        
        # Calculate pixel distance from ground
        ball_y = ball_center[1]
        pixel_height = self.ground_y - ball_y
        
        # Convert to meters
        height_meters = pixel_height / self.pixel_per_meter
        
        # Apply perspective correction (objects farther away appear smaller)
        # Simple linear correction based on vertical position
        perspective_factor = 1.0 + (ball_y / frame_height) * 0.2
        height_meters *= perspective_factor
        
        # Clamp to reasonable values (0 to 10 meters)
        height_meters = max(0, min(height_meters, 10))
        
        return height_meters
    
    def get_ground_level(self):
        """Return estimated ground level in pixels"""
        return self.ground_y if self.ground_y else 0
    
    def get_calibration_info(self):
        """Return calibration parameters for debugging"""
        return {
            'pixel_per_meter': self.pixel_per_meter,
            'ground_y': self.ground_y,
            'reference_height': self.reference_height
        }