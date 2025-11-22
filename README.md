# 🏀 Basketball Tracker - Real-Time Detection & Analytics

An advanced computer vision system for real-time basketball tracking, player detection, shot analysis, and performance metrics using YOLOv8/v9/v11.

![Basketball Tracker Demo](demo_screenshot.png)

## 🎯 Features

### Core Capabilities
- ✅ **Real-time Ball Detection** - Precise basketball tracking with trajectory visualization
- ✅ **Multi-Player Tracking** - Persistent player IDs across frames using IoU matching
- ✅ **Shot Detection** - Automatic identification of shots with peak height analysis
- ✅ **Jump Height Analysis** - Calculate player vertical leap in real-time
- ✅ **Ball Possession Tracking** - Identify which player holds the ball
- ✅ **Movement Heatmaps** - Visualize player positioning and movement patterns
- ✅ **Height Calibration** - Dynamic pixel-to-meter conversion for accurate measurements
- ✅ **Trajectory Prediction** - Predict ball position when temporarily occluded

### Advanced Analytics
- 📊 Frame-by-frame CSV export
- 📈 Shot statistics (count, peak height, duration)
- 🦘 Jump detection per player
- 🎯 Ball possession metrics
- 🗺️ Player movement heatmaps
- ⚡ Real-time performance dashboard

---

## 🛠️ Tech Stack

- **Computer Vision**: OpenCV, YOLOv8/v9/v11 (Ultralytics)
- **Deep Learning**: PyTorch (CUDA support)
- **Data Processing**: NumPy, Pandas, SciPy
- **Language**: Python 3.11

---

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- (Optional) NVIDIA GPU with CUDA for faster processing

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/basketball-tracker.git
cd basketball-tracker
```

2. **Create virtual environment**
```bash
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Mac/Linux)
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download YOLO model** (automatic on first run)
```bash
# The model will auto-download, or manually:
# YOLOv8: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt
# YOLOv11: yolo11x.pt (recommended)
```

---

## 🚀 Quick Start

### Basic Usage

1. **Place your video in the `videos/` folder**
```bash
videos/basketball.mp4
```

2. **Run the tracker**
```bash
python main.py
```

3. **View outputs**
- `output/tracked_video.mp4` - Annotated video
- `output/basketball_analytics.csv` - Frame-by-frame data
- `output/player_heatmap.png` - Movement heatmap

### Keyboard Controls
- **Q** - Quit/Stop processing
- **H** - Toggle heatmap overlay

---

## 📊 Project Structure

```
basketball_tracker/
├── main.py                    # Main entry point
├── tracker.py                 # Ball trajectory tracking
├── calibration.py             # Height calibration
├── shot_analyzer.py           # Shot detection logic
├── player_tracker.py          # Multi-player tracking
├── jump_detector.py           # Jump height analysis
├── heatmap_generator.py       # Movement heatmaps
├── filters.py                 # Kalman & smoothing filters
├── utils.py                   # Visualization utilities
├── calibration_tool.py        # Manual calibration tool
├── train_custom_model.py      # Custom model training
├── requirements.txt           # Dependencies
├── videos/                    # Input videos
├── output/                    # Results
└── models/                    # YOLO models
```

---

## 🎨 Features in Detail

### 1. Ball Detection & Tracking
- Uses YOLOv11x for accurate basketball detection
- Filters by size and aspect ratio for precision
- Exponential smoothing for stable trajectory
- Predictive tracking when ball is occluded

### 2. Player Tracking
- IoU-based matching for persistent IDs
- Tracks up to 10+ players simultaneously
- Collision handling and ID stability
- Per-player statistics (possessions, speed)

### 3. Shot Analysis
- Detects upward ball trajectories
- Calculates release height and peak height
- Measures shot duration and arc
- Auto-generates shot summary statistics

### 4. Calibration System
- Manual calibration tool for precision
- Automatic ground-plane estimation
- Perspective correction algorithms
- Save/load calibration profiles

### 5. Performance Dashboard
- Real-time FPS monitoring
- Active player count
- Shot and jump statistics
- Ball possession tracking

---

## 📈 Performance

| Hardware | Model | FPS | Accuracy |
|----------|-------|-----|----------|
| CPU (i7) | YOLOv8n | 10-15 | Good |
| CPU (i7) | YOLOv11x | 3-5 | Excellent |
| GPU (1660 Ti) | YOLOv8n | 40-50 | Good |
| GPU (1660 Ti) | YOLOv11x | 15-25 | Excellent |

---

## 🎓 What I Learned

This project was my first deep dive into **video-based computer vision** after working primarily with images. Key learnings:

- **Temporal Tracking**: Maintaining object identity across frames
- **Model Evolution**: Hands-on comparison of YOLOv8, v9, and v11 architectures
- **Real-time Optimization**: Balancing accuracy vs speed for production use
- **Multi-object Association**: IoU matching and Hungarian algorithm
- **Filtering Techniques**: Kalman filters and exponential smoothing
- **GPU Acceleration**: CUDA optimization for real-time processing

---

## 🔧 Configuration

### Change YOLO Model
Edit `main.py` line 21:
```python
self.model = YOLO('yolo11x.pt')  # Options: yolov8n/s/m/l/x, yolo11x
```

### Adjust Detection Confidence
Edit `main.py` line ~85:
```python
results = self.model(frame, conf=0.25, iou=0.4, verbose=False)[0]
```

### Enable Manual Calibration
```bash
python calibration_tool.py
```

---

## 📝 Output Format

### CSV Analytics (`basketball_analytics.csv`)
```csv
frame,ball_x,ball_y,ball_height_m,ball_confidence,num_players,ball_holder
1,320,180,1.85,0.92,7,2
2,325,175,1.92,0.94,7,2
...
```

### Console Output
```
🏀 SHOT ANALYSIS SUMMARY:
   Total shots: 12
   Avg peak height: 2.85m
   Max peak height: 3.42m

👥 PLAYER TRACKING SUMMARY:
   Player 0: 4521 frames, 45 possessions
   Player 1: 4489 frames, 38 possessions
```

---

## 🚧 Future Enhancements

- [ ] 3D court reconstruction
- [ ] Player pose estimation
- [ ] Team formation analysis
- [ ] Live streaming support
- [ ] Web-based dashboard
- [ ] Custom dataset training
- [ ] Multi-camera support
- [ ] Shot success prediction

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Ultralytics YOLOv8/v11](https://github.com/ultralytics/ultralytics) - Object detection framework
- [OpenCV](https://opencv.org/) - Computer vision library
- Basketball community datasets on [Roboflow](https://roboflow.com/)

---

## 📧 Contact

**Your Name** - [@your_linkedin](https://linkedin.com/in/your-profile)

Project Link: [https://github.com/YOUR_USERNAME/basketball-tracker](https://github.com/YOUR_USERNAME/basketball-tracker)

---

## 📸 Demo

[Add demo video or GIF here]

### Sample Outputs

| Feature | Screenshot |
|---------|------------|
| Ball Tracking | ![Ball Tracking](screenshots/ball_tracking.png) |
| Player Heatmap | ![Heatmap](output/player_heatmap.png) |
| Shot Detection | ![Shot](screenshots/shot_detection.png) |

---

⭐ **If you found this project helpful, please consider giving it a star!** ⭐