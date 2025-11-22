import numpy as np
from collections import defaultdict, deque

class JumpDetector:
    """
    Detect player jumps and calculate jump height
    """
    def __init__(self, min_jump_threshold=15, cooldown_frames=20):
        """
        Args:
            min_jump_threshold: Minimum vertical displacement (pixels) to count as jump
            cooldown_frames: Frames to wait before detecting next jump
        """
        self.min_jump_threshold = min_jump_threshold
        self.cooldown_frames = cooldown_frames
        
        # Track player positions
        self.player_positions = defaultdict(lambda: deque(maxlen=30))
        self.player_jumps = defaultdict(list)
        self.frames_since_jump = defaultdict(int)
    
    def update(self, player_id, bbox):
        """
        Update jump detector with player position
        
        Args:
            player_id: Player identifier
            bbox: Bounding box (x1, y1, x2, y2)
        """
        # Use bottom of bbox as ground reference
        x1, y1, x2, y2 = bbox
        ground_y = y2  # Bottom of player
        
        # Store position
        self.player_positions[player_id].append(ground_y)
        self.frames_since_jump[player_id] += 1
        
        # Check for jump (upward movement)
        if len(self.player_positions[player_id]) >= 10:
            positions = list(self.player_positions[player_id])
            
            # Calculate vertical displacement
            recent_min = min(positions[-10:])
            current_y = positions[-1]
            
            # Jump detected if player moved up significantly
            displacement = recent_min - current_y  # Positive = upward
            
            if displacement > self.min_jump_threshold:
                if self.frames_since_jump[player_id] > self.cooldown_frames:
                    # Record jump
                    jump_data = {
                        'displacement': displacement,
                        'peak_position': current_y,
                        'ground_position': recent_min
                    }
                    
                    self.player_jumps[player_id].append(jump_data)
                    self.frames_since_jump[player_id] = 0
                    
                    return jump_data
        
        return None
    
    def get_player_jumps(self, player_id):
        """Get all jumps for a player"""
        return self.player_jumps.get(player_id, [])
    
    def get_jump_stats(self, player_id):
        """Get jump statistics for a player"""
        jumps = self.player_jumps.get(player_id, [])
        
        if not jumps:
            return None
        
        displacements = [j['displacement'] for j in jumps]
        
        return {
            'total_jumps': len(jumps),
            'avg_jump_height': np.mean(displacements),
            'max_jump_height': max(displacements),
            'min_jump_height': min(displacements)
        }
    
    def get_all_jump_stats(self):
        """Get jump statistics for all players"""
        all_stats = {}
        for player_id in self.player_jumps.keys():
            stats = self.get_jump_stats(player_id)
            if stats:
                all_stats[player_id] = stats
        return all_stats