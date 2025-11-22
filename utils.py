import cv2
import numpy as np
import pandas as pd

def draw_glow_text(img, text, position, font_scale=0.7, color=(0, 255, 255), 
                   glow_color=(0, 100, 100), thickness=2):
    """Draw text with glow effect for better visibility"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Draw glow (multiple layers)
    for offset in range(3, 0, -1):
        for dx, dy in [(-offset, -offset), (-offset, offset), 
                       (offset, -offset), (offset, offset)]:
            cv2.putText(img, text, (position[0] + dx, position[1] + dy),
                       font, font_scale, glow_color, thickness + 1, cv2.LINE_AA)
    
    # Draw main text
    cv2.putText(img, text, position, font, font_scale, color, thickness, cv2.LINE_AA)
    
    return img


def draw_hud(frame, frame_count, fps, ball_detected, num_players, ball_velocity=0, shot_info=None):
    """
    Draw HUD overlay with analytics
    
    Args:
        frame: Video frame
        frame_count: Current frame number
        fps: Current FPS
        ball_detected: Boolean if ball is detected
        num_players: Number of players detected
        ball_velocity: Ball velocity in pixels/frame
        shot_info: Dictionary with shot information (peak_height, duration)
    """
    height, width = frame.shape[:2]
    
    # Semi-transparent overlay panel
    overlay = frame.copy()
    panel_height = 160 if shot_info else 140
    cv2.rectangle(overlay, (0, 0), (400, panel_height), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    
    # HUD Title
    draw_glow_text(frame, "BASKETBALL TRACKER", (10, 25), 
                   font_scale=0.8, color=(0, 255, 255), thickness=2)
    
    # Frame counter
    draw_glow_text(frame, f"Frame: {frame_count}", (10, 55),
                   font_scale=0.6, color=(255, 255, 255))
    
    # FPS
    fps_color = (0, 255, 0) if fps > 20 else (0, 165, 255)
    draw_glow_text(frame, f"FPS: {fps:.1f}", (10, 80),
                   font_scale=0.6, color=fps_color)
    
    # Ball detection status
    ball_status = "DETECTED" if ball_detected else "NOT FOUND"
    ball_color = (0, 255, 0) if ball_detected else (0, 0, 255)
    draw_glow_text(frame, f"Ball: {ball_status}", (200, 55),
                   font_scale=0.6, color=ball_color)
    
    # Player count
    draw_glow_text(frame, f"Players: {num_players}", (200, 80),
                   font_scale=0.6, color=(255, 255, 255))
    
    # Ball velocity
    if ball_velocity > 0:
        velocity_color = (0, 255, 0) if ball_velocity < 20 else (0, 165, 255)
        draw_glow_text(frame, f"Velocity: {ball_velocity:.1f} px/f", (10, 105),
                       font_scale=0.6, color=velocity_color)
    
    # Shot information
    if shot_info:
        draw_glow_text(frame, "🏀 SHOT IN PROGRESS!", (10, 130),
                       font_scale=0.7, color=(255, 100, 0), thickness=2)
        draw_glow_text(frame, f"Peak: {shot_info['peak_height']:.2f}m", (200, 130),
                       font_scale=0.6, color=(255, 150, 0))
    
    # Legend at bottom
    legend_y = height - 50
    draw_glow_text(frame, "Yellow: Ball | Magenta: Trajectory | Blue: Players",
                   (10, legend_y), font_scale=0.5, color=(200, 200, 200), thickness=1)
    
    # Controls
    draw_glow_text(frame, "Controls: Q=Quit | H=Toggle Heatmap",
                   (10, legend_y + 20), font_scale=0.4, color=(150, 150, 150), thickness=1)
    
    return frame


def export_to_csv(analytics_data, output_path="output/analytics.csv"):
    """
    Export frame-wise analytics to CSV
    
    Args:
        analytics_data: List of dictionaries containing analytics per frame
        output_path: Output CSV file path
    """
    if not analytics_data:
        print("⚠️  No analytics data to export")
        return
    
    # Convert to DataFrame
    df = pd.DataFrame(analytics_data)
    
    # Add computed columns
    if 'ball_height_m' in df.columns:
        # Calculate statistics
        df['height_smoothed'] = df['ball_height_m'].rolling(window=5, center=True).mean()
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"📊 Analytics exported: {output_path}")
    
    # Print summary statistics
    print("\n📈 Analytics Summary:")
    print(f"   Total frames analyzed: {len(df)}")
    
    if 'ball_height_m' in df.columns:
        print(f"   Avg ball height: {df['ball_height_m'].mean():.2f}m")
        print(f"   Max ball height: {df['ball_height_m'].max():.2f}m")
        print(f"   Min ball height: {df['ball_height_m'].min():.2f}m")
    
    if 'num_players' in df.columns:
        print(f"   Avg players detected: {df['num_players'].mean():.1f}")
    
    ball_detection_rate = (df['ball_confidence'] > 0).sum() / len(df) * 100
    print(f"   Ball detection rate: {ball_detection_rate:.1f}%")


def draw_advanced_dashboard(frame, stats):
    """
    Draw advanced performance dashboard - MINIMAL VERSION
    
    Args:
        stats: Dictionary with performance metrics
    """
    height, width = frame.shape[:2]
    
    # Right side - NO BACKGROUND, just text with glow
    panel_x = width - 180
    
    y_offset = 20
    
    # Title
    draw_glow_text(frame, "STATS", (panel_x, y_offset),
                   font_scale=0.6, color=(255, 255, 0), thickness=2)
    y_offset += 28
    
    # Player tracking stats
    if 'tracked_players' in stats:
        draw_glow_text(frame, f"Players: {stats['tracked_players']}", 
                       (panel_x, y_offset), font_scale=0.5, color=(255, 255, 255))
        y_offset += 25
    
    # Shot stats
    if 'total_shots' in stats:
        draw_glow_text(frame, f"Shots: {stats['total_shots']}", 
                       (panel_x, y_offset), font_scale=0.5, color=(0, 255, 255))
        y_offset += 25
    
    if 'avg_shot_height' in stats:
        draw_glow_text(frame, f"Avg: {stats['avg_shot_height']:.1f}m", 
                       (panel_x, y_offset), font_scale=0.5, color=(0, 255, 255))
        y_offset += 25
    
    # Jump stats
    if 'total_jumps' in stats:
        draw_glow_text(frame, f"Jumps: {stats['total_jumps']}", 
                       (panel_x, y_offset), font_scale=0.5, color=(255, 200, 0))
        y_offset += 25
    
    if 'max_jump_height' in stats:
        draw_glow_text(frame, f"Max: {stats['max_jump_height']:.0f}px", 
                       (panel_x, y_offset), font_scale=0.5, color=(255, 200, 0))
        y_offset += 25
    
    # Ball possession stats
    if 'ball_possessions' in stats:
        draw_glow_text(frame, f"Possession: {stats['ball_possessions']}", 
                       (panel_x, y_offset), font_scale=0.5, color=(0, 255, 0))
        y_offset += 25
    
    return frame


def draw_player_labels(frame, tracked_players, player_stats=None):
    """
    Draw player IDs and mini-stats on frame
    
    Args:
        frame: Video frame
        tracked_players: List of tracked player dicts with 'id', 'bbox'
        player_stats: Optional dict of player statistics
    """
    for player in tracked_players:
        player_id = player['id']
        x1, y1, x2, y2 = player['bbox']
        
        # Draw ID above bbox
        label = f"P{player_id}"
        
        # Add stats if available
        if player_stats and player_id in player_stats:
            stats = player_stats[player_id]
            if stats['ball_possessions'] > 0:
                label += f" ({stats['ball_possessions']})"
        
        # Draw label with background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        cv2.rectangle(frame, (x1, y1 - 25), (x1 + label_size[0] + 10, y1), (0, 0, 0), -1)
        cv2.putText(frame, label, (x1 + 5, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    return frame
    """
    Create side-by-side comparison video (optional enhancement)
    """
    cap_orig = cv2.VideoCapture(original_path)
    cap_track = cv2.VideoCapture(tracked_path)
    
    fps = int(cap_orig.get(cv2.CAP_PROP_FPS))
    width = int(cap_orig.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_orig.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width * 2, height))
    
    while True:
        ret1, frame1 = cap_orig.read()
        ret2, frame2 = cap_track.read()
        
        if not ret1 or not ret2:
            break
        
        combined = np.hstack([frame1, frame2])
        out.write(combined)
    
    cap_orig.release()
    cap_track.release()
    out.release()
    
    print(f"✅ Comparison video created: {output_path}")