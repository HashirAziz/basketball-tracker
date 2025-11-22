import numpy as np
from collections import deque

class ShotAnalyzer:
    """
    Analyzes ball trajectory to detect shots and calculate shot metrics
    """
    def __init__(self, min_shot_height=1.5, shot_cooldown=30):
        """
        Args:
            min_shot_height: Minimum height to consider as a shot (meters)
            shot_cooldown: Frames to wait before detecting next shot
        """
        self.min_shot_height = min_shot_height
        self.shot_cooldown = shot_cooldown
        
        self.height_history = deque(maxlen=60)  # Track last 2 seconds at 30fps
        self.shots_detected = []
        self.frames_since_shot = shot_cooldown
        
        self.current_shot = None
        self.in_shot_motion = False
    
    def update(self, ball_height, ball_position, frame_num):
        """
        Update shot analyzer with new ball data
        
        Args:
            ball_height: Current ball height in meters
            ball_position: (x, y) position of ball
            frame_num: Current frame number
        """
        self.frames_since_shot += 1
        
        if ball_height is not None:
            self.height_history.append(ball_height)
        
        # Detect shot motion (upward trajectory above threshold)
        if len(self.height_history) >= 10:
            recent_heights = list(self.height_history)[-10:]
            
            # Check if ball is going up and above minimum height
            is_rising = recent_heights[-1] > recent_heights[0]
            is_high_enough = recent_heights[-1] > self.min_shot_height
            
            if is_rising and is_high_enough and not self.in_shot_motion:
                # Shot detected!
                if self.frames_since_shot >= self.shot_cooldown:
                    self.in_shot_motion = True
                    self.current_shot = {
                        'start_frame': frame_num,
                        'start_height': recent_heights[0],
                        'peak_height': recent_heights[-1],
                        'start_position': ball_position,
                        'trajectory': []
                    }
            
            # Track shot trajectory
            if self.in_shot_motion:
                self.current_shot['trajectory'].append({
                    'frame': frame_num,
                    'height': ball_height,
                    'position': ball_position
                })
                
                # Update peak height
                if ball_height > self.current_shot['peak_height']:
                    self.current_shot['peak_height'] = ball_height
                
                # Detect end of shot (ball coming down)
                if len(recent_heights) >= 5:
                    is_falling = recent_heights[-1] < recent_heights[-5]
                    is_below_threshold = recent_heights[-1] < self.min_shot_height
                    
                    if is_falling and is_below_threshold:
                        # Shot complete
                        self.complete_shot(frame_num, ball_position)
    
    def complete_shot(self, end_frame, end_position):
        """Complete current shot and calculate metrics"""
        if self.current_shot is None:
            return
        
        self.current_shot['end_frame'] = end_frame
        self.current_shot['end_position'] = end_position
        self.current_shot['duration'] = end_frame - self.current_shot['start_frame']
        
        # Calculate shot metrics
        self.current_shot['release_height'] = self.current_shot['start_height']
        self.current_shot['apex_height'] = self.current_shot['peak_height']
        self.current_shot['shot_distance'] = self.calculate_distance(
            self.current_shot['start_position'],
            self.current_shot['end_position']
        )
        
        # Store shot
        self.shots_detected.append(self.current_shot.copy())
        
        print(f"\n🏀 SHOT DETECTED!")
        print(f"   Release Height: {self.current_shot['release_height']:.2f}m")
        print(f"   Peak Height: {self.current_shot['apex_height']:.2f}m")
        print(f"   Duration: {self.current_shot['duration']} frames")
        print(f"   Distance: {self.current_shot['shot_distance']:.1f} pixels")
        
        # Reset
        self.in_shot_motion = False
        self.current_shot = None
        self.frames_since_shot = 0
    
    def calculate_distance(self, pos1, pos2):
        """Calculate Euclidean distance between two positions"""
        if pos1 is None or pos2 is None:
            return 0
        dx = pos2[0] - pos1[0]
        dy = pos2[1] - pos1[1]
        return np.sqrt(dx**2 + dy**2)
    
    def get_shot_summary(self):
        """Get summary of all detected shots"""
        if not self.shots_detected:
            return "No shots detected"
        
        summary = {
            'total_shots': len(self.shots_detected),
            'avg_peak_height': np.mean([s['peak_height'] for s in self.shots_detected]),
            'max_peak_height': max([s['peak_height'] for s in self.shots_detected]),
            'avg_release_height': np.mean([s['release_height'] for s in self.shots_detected]),
        }
        
        return summary
    
    def is_shot_in_progress(self):
        """Check if a shot is currently being tracked"""
        return self.in_shot_motion
    
    def get_current_shot_info(self):
        """Get info about current shot"""
        if self.current_shot:
            return {
                'peak_height': self.current_shot['peak_height'],
                'duration': len(self.current_shot['trajectory'])
            }
        return None