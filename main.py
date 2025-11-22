import cv2
import numpy as np
from ultralytics import YOLO
from tracker import BallTracker
from calibration import HeightCalibrator
from shot_analyzer import ShotAnalyzer
from player_tracker import PlayerTracker
from jump_detector import JumpDetector
from heatmap_generator import HeatmapGenerator
from utils import draw_hud, draw_advanced_dashboard, draw_player_labels, export_to_csv
import time

class BasketballTracker:
    def __init__(self, video_path, output_path="output/tracked_video.mp4"):
        self.video_path = video_path
        self.output_path = output_path
        
        # Load YOLOv8 model - Optimized for CPU/GPU
        print("Loading YOLOv8 model...")
        # Auto-detect: Use larger model if GPU available, nano if CPU
        import torch
        if torch.cuda.is_available():
            print("✅ GPU detected! Using YOLOv8x for best accuracy...")
            self.model = YOLO('yolov8x.pt')
        else:
            print("⚠️  CPU mode - Using YOLOv8n for speed...")
            self.model = YOLO('yolov8n.pt')  # Nano = fastest for CPU
        
        # Video capture
        self.cap = cv2.VideoCapture(video_path)
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Initialize components (after frame dimensions are known)
        self.ball_tracker = BallTracker(max_trajectory_length=30)
        self.calibrator = HeightCalibrator()
        self.shot_analyzer = ShotAnalyzer(min_shot_height=1.8)
        self.player_tracker = PlayerTracker()
        self.jump_detector = JumpDetector()
        self.heatmap_generator = HeatmapGenerator(self.frame_width, self.frame_height)
        
        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = cv2.VideoWriter(output_path, fourcc, self.fps, 
                                   (self.frame_width, self.frame_height))
        
        # Force GPU if available
        import torch
        if torch.cuda.is_available():
            self.model.to('cuda')
            print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠️  GPU not available - using CPU (slower)")
        
        # Analytics storage
        self.analytics_data = []
        self.show_heatmap = False  # Toggle for heatmap overlay
        
        print(f"✅ Video loaded: {self.frame_width}x{self.frame_height} @ {self.fps} FPS")
    
    def process_video(self):
        frame_count = 0
        start_time = time.time()
        
        print("Starting video processing...")
        
        # Create resizable window
        cv2.namedWindow('Basketball Tracker', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Basketball Tracker', 1280, 720)  # Bigger window
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Run YOLO detection
            results = self.model(frame, conf=0.25, iou=0.4, verbose=False)[0]
            
            # Extract detections with improved ball filtering
            ball_detected = None
            ball_candidates = []
            players = []
            
            for box in results.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                
                # Class 32 = sports ball, Class 0 = person
                if cls == 32:  # Sports ball
                    # Filter by size and aspect ratio (basketball is round)
                    width = x2 - x1
                    height = y2 - y1
                    aspect_ratio = width / height if height > 0 else 0
                    
                    # Basketball should be roughly circular (aspect ratio near 1.0)
                    # and reasonable size (not too small/large)
                    if 0.7 <= aspect_ratio <= 1.3 and 10 <= width <= 100 and 10 <= height <= 100:
                        ball_candidates.append({
                            'bbox': (x1, y1, x2, y2),
                            'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                            'conf': conf,
                            'size': width * height
                        })
                        
                elif cls == 0:  # Person/Player
                    players.append({
                        'bbox': (x1, y1, x2, y2),
                        'center': ((x1 + x2) // 2, (y1 + y2) // 2),
                        'conf': conf
                    })
            
            # Select best ball candidate (highest confidence + reasonable size)
            if ball_candidates:
                # Prefer medium-sized balls with high confidence
                ball_detected = max(ball_candidates, key=lambda x: x['conf'] * 0.7 + (1 - abs(x['size'] - 900) / 900) * 0.3)
            
            # Track players with persistent IDs
            tracked_players = self.player_tracker.update(players)
            
            # Update tracker and calibrator
            if ball_detected:
                self.ball_tracker.update(ball_detected['center'])
                
                # Calibrate and calculate height
                ball_height = self.calibrator.calculate_height(
                    ball_detected['center'], 
                    self.frame_height
                )
                
                # Find ball holder
                ball_holder_idx = self.find_ball_holder(ball_detected, tracked_players)
                
                # Update shot analyzer
                self.shot_analyzer.update(ball_height, ball_detected['center'], frame_count)
                
                # Mark ball possession
                if ball_holder_idx is not None and len(tracked_players) > ball_holder_idx:
                    holder_id = tracked_players[ball_holder_idx].get('id')
                    if holder_id is not None:
                        self.player_tracker.mark_ball_possession(holder_id)
                
                # Draw everything
                frame = self.draw_detections(frame, ball_detected, tracked_players, 
                                            ball_holder_idx, ball_height)
                
                # Store analytics
                self.analytics_data.append({
                    'frame': frame_count,
                    'ball_x': ball_detected['center'][0],
                    'ball_y': ball_detected['center'][1],
                    'ball_height_m': round(ball_height, 2),
                    'ball_confidence': round(ball_detected['conf'], 2),
                    'num_players': len(tracked_players),
                    'ball_holder': ball_holder_idx if ball_holder_idx is not None else -1
                })
            else:
                # Ball not detected - try prediction
                self.ball_tracker.update(None)
                predicted_pos = self.ball_tracker.predict_next_position()
                
                if predicted_pos:
                    # Draw predicted position
                    cv2.circle(frame, predicted_pos, 8, (0, 255, 255), 2)
                    cv2.putText(frame, "PREDICTED", (predicted_pos[0] + 10, predicted_pos[1] - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                
                # No ball detected
                frame = self.draw_detections(frame, None, tracked_players, None, 0)
            
            # Update jump detector for all players
            for player in tracked_players:
                jump_data = self.jump_detector.update(player['id'], player['bbox'])
                if jump_data:
                    print(f"🦘 Player {player['id']} jumped! Height: {jump_data['displacement']:.0f}px")
            
            # Update heatmap
            self.heatmap_generator.add_positions([p['center'] for p in tracked_players])
            
            # Draw player labels with IDs
            player_stats = self.player_tracker.get_all_stats()
            frame = draw_player_labels(frame, tracked_players, player_stats)
            
            # Draw HUD
            fps_current = frame_count / (time.time() - start_time)
            ball_velocity = self.ball_tracker.get_velocity() if ball_detected else 0
            shot_info = self.shot_analyzer.get_current_shot_info()
            frame = draw_hud(frame, frame_count, fps_current, 
                           ball_detected is not None, len(tracked_players), ball_velocity, shot_info)
            
            # Draw advanced dashboard
            dashboard_stats = {
                'tracked_players': len(tracked_players),
                'total_shots': len(self.shot_analyzer.shots_detected),
                'ball_possessions': sum(s['ball_possessions'] for s in player_stats.values())
            }
            
            # Add jump stats
            jump_stats = self.jump_detector.get_all_jump_stats()
            if jump_stats:
                total_jumps = sum(s['total_jumps'] for s in jump_stats.values())
                max_jump = max(s['max_jump_height'] for s in jump_stats.values())
                dashboard_stats['total_jumps'] = total_jumps
                dashboard_stats['max_jump_height'] = max_jump
            
            # Add shot stats if available
            shot_summary = self.shot_analyzer.get_shot_summary()
            if isinstance(shot_summary, dict):
                dashboard_stats['avg_shot_height'] = shot_summary['avg_peak_height']
            
            frame = draw_advanced_dashboard(frame, dashboard_stats)
            
            # Optionally overlay heatmap (toggle with 'H' key)
            if self.show_heatmap:
                heatmap_overlay = self.heatmap_generator.generate_heatmap(frame, sigma=3.0)
                frame = heatmap_overlay
            
            # Write frame
            self.out.write(frame)
            
            # Display (optional - comment out for faster processing)
            cv2.imshow('Basketball Tracker', frame)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('h'):
                # Toggle heatmap
                self.show_heatmap = not self.show_heatmap
                status = "ON" if self.show_heatmap else "OFF"
                print(f"🗺️  Heatmap overlay: {status}")
            
            # Progress
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames... FPS: {fps_current:.1f}")
        
        # Cleanup
        self.cap.release()
        self.out.release()
        cv2.destroyAllWindows()
        
        # Export analytics
        export_to_csv(self.analytics_data, "output/basketball_analytics.csv")
        
        # Generate and save heatmap
        print("\n📊 Generating player movement heatmap...")
        ret, bg_frame = cv2.VideoCapture(self.video_path).read()
        if ret:
            self.heatmap_generator.save_heatmap("output/player_heatmap.png", bg_frame)
        
        # Print shot summary
        shot_summary = self.shot_analyzer.get_shot_summary()
        if isinstance(shot_summary, dict):
            print(f"\n🏀 SHOT ANALYSIS SUMMARY:")
            print(f"   Total shots: {shot_summary['total_shots']}")
            print(f"   Avg peak height: {shot_summary['avg_peak_height']:.2f}m")
            print(f"   Max peak height: {shot_summary['max_peak_height']:.2f}m")
        
        # Print player stats
        print(f"\n👥 PLAYER TRACKING SUMMARY:")
        player_stats = self.player_tracker.get_all_stats()
        for player_id, stats in player_stats.items():
            print(f"   Player {player_id}: {stats['frames_tracked']} frames, "
                  f"{stats['ball_possessions']} possessions")
        
        # Print jump stats
        jump_stats = self.jump_detector.get_all_jump_stats()
        if jump_stats:
            print(f"\n🦘 JUMP ANALYSIS SUMMARY:")
            for player_id, stats in jump_stats.items():
                print(f"   Player {player_id}: {stats['total_jumps']} jumps, "
                      f"Max: {stats['max_jump_height']:.0f}px, Avg: {stats['avg_jump_height']:.0f}px")
        
        elapsed = time.time() - start_time
        print(f"\n✅ Processing complete!")
        print(f"📊 Total frames: {frame_count}")
        print(f"⏱️  Time elapsed: {elapsed:.2f}s")
        print(f"🎥 Average FPS: {frame_count/elapsed:.1f}")
        print(f"💾 Output saved: {self.output_path}")
        print(f"📈 Analytics saved: output/basketball_analytics.csv")
    
    def find_ball_holder(self, ball, players):
        """Find which player is holding the ball"""
        if not players or not ball:
            return None
        
        ball_center = ball['center']
        ball_bbox = ball['bbox']
        min_dist = float('inf')
        holder_idx = None
        
        for idx, player in enumerate(players):
            px1, py1, px2, py2 = player['bbox']
            
            # Expand player box slightly for better detection
            expand = 20
            px1_exp = px1 - expand
            py1_exp = py1 - expand
            px2_exp = px2 + expand
            py2_exp = py2 + expand
            
            # Check if ball center is within expanded player bounding box
            if px1_exp <= ball_center[0] <= px2_exp and py1_exp <= ball_center[1] <= py2_exp:
                # Also check if ball is in front of player (y-coordinate check)
                # Ball should be near player's hands (upper body)
                player_upper_y = py1 + (py2 - py1) * 0.6  # Upper 60% of body
                
                if ball_center[1] <= player_upper_y:
                    return idx
            
            # Otherwise, find closest player to ball
            player_center = player['center']
            dist = np.sqrt((ball_center[0] - player_center[0])**2 + 
                          (ball_center[1] - player_center[1])**2)
            
            # Only consider if ball is reasonably close (within 100 pixels)
            if dist < 100 and dist < min_dist:
                min_dist = dist
                holder_idx = idx
        
        return holder_idx
    
    def draw_detections(self, frame, ball, players, ball_holder_idx, ball_height):
        """Draw all detections on frame"""
        # Draw players FIRST (so ball appears on top)
        for idx, player in enumerate(players):
            x1, y1, x2, y2 = player['bbox']
            
            # Ball holder gets GREEN box, others get BLUE
            is_holder = (ball_holder_idx is not None and idx == ball_holder_idx)
            
            if is_holder:
                color = (0, 255, 0)  # BRIGHT GREEN for ball holder
                thickness = 4
                label = "⚽ BALL HOLDER"
                label_color = (0, 255, 0)
                
                # Green glow effect
                cv2.rectangle(frame, (x1-2, y1-2), (x2+2, y2+2), (0, 200, 0), 6)
            else:
                color = (255, 100, 0)  # BLUE for other players
                thickness = 2
                label = None
                label_color = (255, 100, 0)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Label ONLY for ball holder
            if is_holder and label:
                text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                # Green background
                cv2.rectangle(frame, (x1, y1 - 35), (x1 + text_size[0] + 10, y1 - 5), (0, 255, 0), -1)
                # Black text for contrast
                cv2.putText(frame, label, (x1 + 5, y1 - 12),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Draw ball - ALWAYS BRIGHT YELLOW
        if ball:
            x1, y1, x2, y2 = ball['bbox']
            cx, cy = ball['center']
            
            # BRIGHT YELLOW bounding box - thicker and more visible
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 4)
            
            # Ball center - RED dot with YELLOW ring
            cv2.circle(frame, (cx, cy), 7, (0, 0, 255), -1)  # Red center
            cv2.circle(frame, (cx, cy), 10, (0, 255, 255), 3)  # Yellow ring
            
            # Height label with semi-transparent black background
            height_text = f"{ball_height:.2f}m"
            text_size = cv2.getTextSize(height_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            
            # Background for text
            bg_x1, bg_y1 = cx + 12, cy - 40
            bg_x2, bg_y2 = cx + text_size[0] + 22, cy - 8
            overlay = frame.copy()
            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
            
            # Height text - YELLOW
            cv2.putText(frame, height_text, (cx + 17, cy - 16),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Confidence badge
            conf_text = f"{ball['conf']*100:.0f}%"
            cv2.putText(frame, conf_text, (x1, y1 - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # Draw trajectory with enhanced visibility
            trajectory_fade = self.ball_tracker.get_trajectory_with_fade()
            if len(trajectory_fade) > 1:
                for i in range(1, len(trajectory_fade)):
                    point1, alpha1 = trajectory_fade[i-1]
                    point2, alpha2 = trajectory_fade[i]
                    
                    # Bright magenta/pink color with fade
                    color_intensity = int(200 * alpha2 + 55)  # 55-255 range
                    color = (color_intensity, 0, 255)  # Bright magenta
                    thickness = max(2, int(4 * alpha2))  # 2-4 pixels thick
                    
                    cv2.line(frame, point1, point2, color, thickness, cv2.LINE_AA)
                
                # Draw dots at each trajectory point for better visibility
                for point, alpha in trajectory_fade[-10:]:  # Last 10 points
                    color_intensity = int(200 * alpha + 55)
                    cv2.circle(frame, point, 3, (color_intensity, 0, 255), -1)
        
        return frame


def main():
    print("=" * 60)
    print("🏀 Basketball Tracker - Real-time Detection & Analysis")
    print("=" * 60)
    
    # Video path - UPDATE THIS
    video_path = "videos/basketball.mp4"
    
    # Check if video exists
    import os
    if not os.path.exists(video_path):
        print(f"❌ Error: Video not found at {video_path}")
        print("Please place your basketball video in the 'videos' folder")
        return
    
    # Initialize and run
    tracker = BasketballTracker(video_path)
    tracker.process_video()


if __name__ == "__main__":
    main()