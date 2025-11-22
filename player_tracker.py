import numpy as np
from collections import defaultdict, deque

class PlayerTracker:
    """
    Multi-object tracker for players using IoU matching
    Assigns persistent IDs to players across frames
    """
    def __init__(self, iou_threshold=0.3, max_age=30):
        """
        Args:
            iou_threshold: Minimum IoU for matching
            max_age: Frames before removing lost player
        """
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        
        self.next_id = 0
        self.tracked_players = {}  # {id: player_data}
        
        # Statistics per player
        self.player_stats = defaultdict(lambda: {
            'positions': deque(maxlen=100),
            'ball_possessions': 0,
            'frames_tracked': 0,
            'avg_speed': 0,
            'max_speed': 0
        })
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union"""
        x1, y1, x2, y2 = box1
        x1_p, y1_p, x2_p, y2_p = box2
        
        # Intersection area
        xi1 = max(x1, x1_p)
        yi1 = max(y1, y1_p)
        xi2 = min(x2, x2_p)
        yi2 = min(y2, y2_p)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        
        # Union area
        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (x2_p - x1_p) * (y2_p - y1_p)
        union_area = box1_area + box2_area - inter_area
        
        if union_area == 0:
            return 0
        
        return inter_area / union_area
    
    def update(self, detections):
        """
        Update tracker with new detections
        
        Args:
            detections: List of detection dicts with 'bbox', 'center', 'conf'
        
        Returns:
            List of tracked players with IDs
        """
        # Age existing tracks
        for player_id in list(self.tracked_players.keys()):
            self.tracked_players[player_id]['age'] += 1
            
            # Remove old tracks
            if self.tracked_players[player_id]['age'] > self.max_age:
                del self.tracked_players[player_id]
        
        if not detections:
            return []
        
        # Match detections to existing tracks
        matched_ids = set()
        unmatched_detections = []
        
        for det in detections:
            det_bbox = det['bbox']
            best_match_id = None
            best_iou = self.iou_threshold
            
            # Find best matching existing player
            for player_id, player_data in self.tracked_players.items():
                if player_id in matched_ids:
                    continue
                
                iou = self.calculate_iou(det_bbox, player_data['bbox'])
                
                if iou > best_iou:
                    best_iou = iou
                    best_match_id = player_id
            
            if best_match_id is not None:
                # Update existing track
                self.tracked_players[best_match_id]['bbox'] = det_bbox
                self.tracked_players[best_match_id]['center'] = det['center']
                self.tracked_players[best_match_id]['conf'] = det['conf']
                self.tracked_players[best_match_id]['age'] = 0
                
                # Update statistics
                self.update_player_stats(best_match_id, det['center'])
                
                matched_ids.add(best_match_id)
                det['id'] = best_match_id
            else:
                unmatched_detections.append(det)
        
        # Create new tracks for unmatched detections
        for det in unmatched_detections:
            new_id = self.next_id
            self.next_id += 1
            
            self.tracked_players[new_id] = {
                'bbox': det['bbox'],
                'center': det['center'],
                'conf': det['conf'],
                'age': 0
            }
            
            det['id'] = new_id
            self.player_stats[new_id]['positions'].append(det['center'])
        
        # Return all detections with IDs
        tracked_list = []
        for det in detections:
            if 'id' in det:
                tracked_list.append(det)
        
        return tracked_list
    
    def update_player_stats(self, player_id, position):
        """Update movement statistics for a player"""
        stats = self.player_stats[player_id]
        stats['positions'].append(position)
        stats['frames_tracked'] += 1
        
        # Calculate speed
        if len(stats['positions']) >= 2:
            prev_pos = stats['positions'][-2]
            dx = position[0] - prev_pos[0]
            dy = position[1] - prev_pos[1]
            speed = np.sqrt(dx**2 + dy**2)
            
            stats['avg_speed'] = (stats['avg_speed'] * (stats['frames_tracked'] - 1) + speed) / stats['frames_tracked']
            stats['max_speed'] = max(stats['max_speed'], speed)
    
    def mark_ball_possession(self, player_id):
        """Mark that a player has the ball"""
        if player_id in self.player_stats:
            self.player_stats[player_id]['ball_possessions'] += 1
    
    def get_player_stats(self, player_id):
        """Get statistics for a specific player"""
        return self.player_stats.get(player_id, None)
    
    def get_all_stats(self):
        """Get statistics for all tracked players"""
        return dict(self.player_stats)
    
    def get_heatmap_data(self, player_id=None):
        """Get position data for heatmap generation"""
        if player_id is not None:
            if player_id in self.player_stats:
                return list(self.player_stats[player_id]['positions'])
            return []
        
        # All players
        all_positions = []
        for stats in self.player_stats.values():
            all_positions.extend(list(stats['positions']))
        return all_positions