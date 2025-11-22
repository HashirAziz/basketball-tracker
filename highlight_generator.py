import cv2
import numpy as np

class HighlightGenerator:
    """
    Automatically generate highlight reel from tracked video
    """
    def __init__(self, video_path, output_path="output/highlights.mp4"):
        self.video_path = video_path
        self.output_path = output_path
        self.highlight_moments = []
    
    def add_highlight(self, frame_number, duration=90, label="Highlight"):
        """
        Add a highlight moment
        
        Args:
            frame_number: Frame where highlight occurs
            duration: Frames to include (before and after)
            label: Description of highlight
        """
        self.highlight_moments.append({
            'frame': frame_number,
            'start': max(0, frame_number - duration // 2),
            'end': frame_number + duration // 2,
            'duration': duration,
            'label': label
        })
    
    def generate_highlights(self, fps=30):
        """Generate highlight reel video"""
        if not self.highlight_moments:
            print("⚠️  No highlights to generate")
            return
        
        # Sort by frame number
        self.highlight_moments.sort(key=lambda x: x['frame'])
        
        cap = cv2.VideoCapture(self.video_path)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, fps, 
                             (frame_width, frame_height))
        
        print(f"\n🎬 Generating highlight reel with {len(self.highlight_moments)} moments...")
        
        for idx, moment in enumerate(self.highlight_moments):
            print(f"   Processing highlight {idx + 1}/{len(self.highlight_moments)}: {moment['label']}")
            
            # Seek to start frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, moment['start'])
            
            frames_to_write = moment['end'] - moment['start']
            
            for i in range(frames_to_write):
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Add highlight label
                self.add_highlight_overlay(frame, moment['label'], idx + 1)
                
                out.write(frame)
        
        cap.release()
        out.release()
        
        print(f"✅ Highlight reel saved: {self.output_path}")
    
    def add_highlight_overlay(self, frame, label, highlight_num):
        """Add overlay to highlight frame"""
        height, width = frame.shape[:2]
        
        # Top banner
        cv2.rectangle(frame, (0, 0), (width, 60), (0, 0, 0), -1)
        
        # Title
        cv2.putText(frame, f"HIGHLIGHT #{highlight_num}", (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Label
        cv2.putText(frame, label, (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def auto_detect_highlights(self, shot_analyzer, jump_detector, min_shot_height=2.5, min_jump=20):
        """
        Automatically detect highlight moments from analyzers
        
        Args:
            shot_analyzer: ShotAnalyzer instance
            jump_detector: JumpDetector instance
            min_shot_height: Minimum shot height for highlight
            min_jump: Minimum jump height for highlight
        """
        # Add shot highlights
        for shot in shot_analyzer.shots_detected:
            if shot['peak_height'] >= min_shot_height:
                self.add_highlight(
                    shot['start_frame'],
                    duration=shot['duration'] + 30,
                    label=f"HIGH SHOT - {shot['peak_height']:.2f}m"
                )
        
        # Add jump highlights
        all_jump_stats = jump_detector.get_all_jump_stats()
        for player_id, stats in all_jump_stats.items():
            player_jumps = jump_detector.get_player_jumps(player_id)
            for jump in player_jumps:
                if jump['displacement'] >= min_jump:
                    # Would need frame tracking - simplified here
                    print(f"   Detected highlight jump: Player {player_id}, {jump['displacement']:.0f}px")
        
        print(f"✅ Auto-detected {len(self.highlight_moments)} highlight moments")