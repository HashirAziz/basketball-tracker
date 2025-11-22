from collections import deque
import numpy as np

class BallTracker:
    """
    Tracks basketball trajectory using deque and exponential smoothing
    """
    def __init__(self, max_trajectory_length=30, smoothing_factor=0.3):
        self.trajectory = deque(maxlen=max_trajectory_length)
        self.smoothing_factor = smoothing_factor
        self.last_position = None
        self.smoothed_position = None
        self.frames_since_detection = 0
        self.max_prediction_frames = 10
        
    def update(self, ball_center):
        """
        Update tracker with new ball position
        
        Args:
            ball_center: tuple (x, y) of ball center
        """
        if ball_center is None:
            self.frames_since_detection += 1
            return
        
        self.frames_since_detection = 0
        
        # Apply exponential smoothing
        if self.smoothed_position is None:
            self.smoothed_position = ball_center
        else:
            # Exponential moving average
            self.smoothed_position = (
                int(self.smoothing_factor * ball_center[0] + 
                    (1 - self.smoothing_factor) * self.smoothed_position[0]),
                int(self.smoothing_factor * ball_center[1] + 
                    (1 - self.smoothing_factor) * self.smoothed_position[1])
            )
        
        # Add to trajectory
        self.trajectory.append(self.smoothed_position)
        self.last_position = ball_center
    
    def get_trajectory(self):
        """Return list of trajectory points"""
        return list(self.trajectory)
    
    def get_trajectory_with_fade(self):
        """Return trajectory with fading effect (newer = brighter)"""
        trajectory_list = list(self.trajectory)
        total_points = len(trajectory_list)
        
        # Create list of (point, alpha) tuples
        trajectory_with_alpha = []
        for i, point in enumerate(trajectory_list):
            alpha = (i + 1) / total_points  # Fade from 0 to 1
            trajectory_with_alpha.append((point, alpha))
        
        return trajectory_with_alpha
    
    def get_velocity(self):
        """Calculate ball velocity from recent trajectory"""
        if len(self.trajectory) < 2:
            return 0
        
        recent_points = list(self.trajectory)[-5:]  # Last 5 points
        
        if len(recent_points) < 2:
            return 0
        
        # Calculate displacement
        dx = recent_points[-1][0] - recent_points[0][0]
        dy = recent_points[-1][1] - recent_points[0][1]
        
        velocity = np.sqrt(dx**2 + dy**2) / len(recent_points)
        return velocity
    
    def is_moving_up(self):
        """Check if ball is moving upward"""
        if len(self.trajectory) < 5:
            return False
        
        recent_points = list(self.trajectory)[-5:]
        
        # Compare y coordinates (smaller y = higher on screen)
        return recent_points[-1][1] < recent_points[0][1]
    
    def predict_next_position(self):
        """Predict next ball position based on velocity"""
        if len(self.trajectory) < 2:
            return None
        
        if self.frames_since_detection > self.max_prediction_frames:
            return None
        
        # Calculate velocity from recent trajectory
        recent = list(self.trajectory)[-5:]
        if len(recent) < 2:
            return None
        
        # Average velocity
        dx = (recent[-1][0] - recent[0][0]) / len(recent)
        dy = (recent[-1][1] - recent[0][1]) / len(recent)
        
        # Predict next position
        predicted_x = int(recent[-1][0] + dx * self.frames_since_detection)
        predicted_y = int(recent[-1][1] + dy * self.frames_since_detection)
        
        return (predicted_x, predicted_y)
    
    def clear(self):
        """Clear trajectory history"""
        self.trajectory.clear()
        self.last_position = None
        self.smoothed_position = None
        self.frames_since_detection = 0