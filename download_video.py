"""
Download basketball video from YouTube for testing
Requires: pip install yt-dlp
"""

import subprocess
import os

def download_basketball_video():
    """Download a short basketball clip from YouTube"""
    
    # Install yt-dlp if not present
    try:
        import yt_dlp
    except ImportError:
        print("Installing yt-dlp...")
        subprocess.run(["pip", "install", "yt-dlp"], check=True)
        import yt_dlp
    
    # Create videos directory
    os.makedirs("videos", exist_ok=True)
    
    # Sample basketball videos (short clips for testing)
    video_urls = [
        "https://www.youtube.com/watch?v=HNHXvaqdSDI",  # Basketball highlights
        "https://www.youtube.com/watch?v=WjBwhWKk6aw",  # Basketball game
    ]
    
    print("🏀 Downloading basketball video for testing...")
    print("Select a video:")
    print("1. Basketball highlights (recommended)")
    print("2. Full game footage")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    url = video_urls[0] if choice == "1" else video_urls[1]
    
    ydl_opts = {
        'format': 'best[height<=720]',  # 720p max for faster processing
        'outtmpl': 'videos/basketball.%(ext)s',
        'quiet': False,
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        
        print("\n✅ Video downloaded successfully!")
        print("📁 Location: videos/basketball.mp4")
        print("\nYou can now run: python main.py")
        
    except Exception as e:
        print(f"❌ Error downloading video: {e}")
        print("\n💡 Alternative: Download any basketball video manually")
        print("   - Go to YouTube and find a basketball game")
        print("   - Use any online YouTube downloader")
        print("   - Save as: videos/basketball.mp4")


if __name__ == "__main__":
    download_basketball_video()