import numpy as np

class KalmanFilter:
    """
    Simple 2D Kalman Filter for ball position tracking
    Reduces jitter and provides smooth trajectory
    """
    def __init__(self):
        # State: [x, y, vx, vy] - position and velocity
        self.state = np.zeros(4)
        
        # State covariance matrix
        self.P = np.eye(4) * 1000
        
        # Process noise covariance
        self.Q = np.eye(4) * 0.1
        
        # Measurement noise covariance
        self.R = np.eye(2) * 10
        
        # State transition matrix
        self.F = np.array([
            [1, 0, 1, 0],  # x = x + vx
            [0, 1, 0, 1],  # y = y + vy
            [0, 0, 1, 0],  # vx = vx
            [0, 0, 0, 1]   # vy = vy
        ])
        
        # Measurement matrix
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        self.initialized = False
    
    def predict(self):
        """Predict next state"""
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        return self.state[:2]  # Return predicted position
    
    def update(self, measurement):
        """Update with new measurement"""
        measurement = np.array(measurement)
        
        if not self.initialized:
            self.state[:2] = measurement
            self.initialized = True
            return measurement
        
        # Predict
        self.predict()
        
        # Update
        y = measurement - (self.H @ self.state)  # Innovation
        S = self.H @ self.P @ self.H.T + self.R  # Innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        
        self.state = self.state + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        
        return self.state[:2]  # Return filtered position
    
    def get_velocity(self):
        """Get estimated velocity"""
        return self.state[2:]


class MovingAverageFilter:
    """
    Simple moving average filter for smoothing
    """
    def __init__(self, window_size=5):
        self.window_size = window_size
        self.buffer_x = []
        self.buffer_y = []
    
    def update(self, position):
        """Update with new position"""
        if position is None:
            return None
        
        self.buffer_x.append(position[0])
        self.buffer_y.append(position[1])
        
        if len(self.buffer_x) > self.window_size:
            self.buffer_x.pop(0)
            self.buffer_y.pop(0)
        
        # Return average
        avg_x = sum(self.buffer_x) / len(self.buffer_x)
        avg_y = sum(self.buffer_y) / len(self.buffer_y)
        
        return (int(avg_x), int(avg_y))
    
    def clear(self):
        """Clear buffer"""
        self.buffer_x.clear()
        self.buffer_y.clear()


class LowPassFilter:
    """
    Low-pass filter (exponential smoothing)
    Already implemented in tracker.py but provided here for completeness
    """
    def __init__(self, alpha=0.3):
        self.alpha = alpha  # Smoothing factor (0-1)
        self.filtered_value = None
    
    def update(self, new_value):
        """Update with new value"""
        if new_value is None:
            return self.filtered_value
        
        if self.filtered_value is None:
            self.filtered_value = new_value
        else:
            # Exponential moving average
            self.filtered_value = (
                int(self.alpha * new_value[0] + (1 - self.alpha) * self.filtered_value[0]),
                int(self.alpha * new_value[1] + (1 - self.alpha) * self.filtered_value[1])
            )
        
        return self.filtered_value
    
    def clear(self):
        """Reset filter"""
        self.filtered_value = None