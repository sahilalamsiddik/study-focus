import cv2
import numpy as np
import time
import pygame
from collections import deque

# Initialize pygame for sound
pygame.mixer.init()

class RobustStudyMonitor:
    def __init__(self):
        print("Initializing Study Monitor...")
        
        # Load multiple cascade classifiers for better detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.face_cascade_alt = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
        # Initialize camera with optimal settings
        self.cap = cv2.VideoCapture(0)
        
        # Set camera properties for better low-light performance
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Try to set auto exposure and brightness (may not work on all cameras)
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        self.cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.6)
        self.cap.set(cv2.CAP_PROP_CONTRAST, 0.6)
        self.cap.set(cv2.CAP_PROP_GAIN, 50)
        
        # Tracking variables
        self.looking_away_start = None
        self.alert_threshold = 5  # seconds before alert
        self.is_alert_playing = False
        
        # Multi-frame smoothing buffers
        self.face_detected_buffer = deque(maxlen=10)
        self.eyes_detected_buffer = deque(maxlen=10)
        
        # Statistics
        self.study_time = 0
        self.away_time = 0
        self.last_update = time.time()
        
        # Calibration for position tracking
        self.face_positions = deque(maxlen=30)
        self.calibrated_center = None
        self.calibration_complete = False
        
        # Create alert sound
        self.create_alert_sound()
        
        print("✓ Initialization complete!")
        
    def create_alert_sound(self):
        """Generate a simple alert beep sound"""
        sample_rate = 22050
        duration = 0.5
        frequency = 800
        
        t = np.linspace(0, duration, int(sample_rate * duration))
        wave = np.sin(2 * np.pi * frequency * t)
        wave = (wave * 32767).astype(np.int16)
        stereo_wave = np.column_stack((wave, wave))
        
        self.alert_sound = pygame.sndarray.make_sound(stereo_wave)
    
    def enhance_frame(self, frame):
        """Enhance frame for better detection in low light"""
        # Convert to LAB color space
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        
        # Merge back
        enhanced_lab = cv2.merge([l_enhanced, a, b])
        enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        
        # Additional denoising
        enhanced = cv2.bilateralFilter(enhanced, 5, 50, 50)
        
        return enhanced
    
    def detect_face_and_attention(self, frame):
        """Detect if user is looking at screen with enhanced accuracy"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply histogram equalization for better contrast
        gray = cv2.equalizeHist(gray)
        
        # Try primary face detection with multiple scales
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1,  # More sensitive
            minNeighbors=3,   # Lower for better detection
            minSize=(80, 80)  # Reasonable minimum face size
        )
        
        # If no faces found, try alternative cascade
        if len(faces) == 0:
            faces = self.face_cascade_alt.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(80, 80)
            )
        
        face_detected = len(faces) > 0
        eyes_detected = False
        face_center = None
        
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Calculate face center
            face_center = (x + w//2, y + h//2)
            
            # ROI for eyes (upper 60% of face)
            roi_gray = gray[y:y+int(h*0.6), x:x+w]
            roi_color = frame[y:y+int(h*0.6), x:x+w]
            
            # Detect eyes with adjusted parameters
            eyes = self.eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.05,  # More sensitive
                minNeighbors=2,    # Lower threshold
                minSize=(20, 20)
            )
            
            if len(eyes) >= 1:  # At least one eye visible
                eyes_detected = True
                for (ex, ey, ew, eh) in eyes[:2]:  # Draw max 2 eyes
                    cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
                    cv2.circle(roi_color, (ex + ew//2, ey + eh//2), 5, (0, 255, 255), -1)
        
        # Buffer the detections for smoothing
        self.face_detected_buffer.append(face_detected)
        self.eyes_detected_buffer.append(eyes_detected)
        
        # Smoothed results (require majority vote)
        smoothed_face = sum(self.face_detected_buffer) >= 5
        smoothed_eyes = sum(self.eyes_detected_buffer) >= 4
        
        # Position-based tracking
        is_centered = True
        if face_center:
            self.face_positions.append(face_center)
            
            # Calibration phase
            if not self.calibration_complete and len(self.face_positions) >= 30:
                # Calculate average position
                avg_x = sum(p[0] for p in self.face_positions) // len(self.face_positions)
                avg_y = sum(p[1] for p in self.face_positions) // len(self.face_positions)
                self.calibrated_center = (avg_x, avg_y)
                self.calibration_complete = True
                print(f"✓ Calibration complete! Center position: {self.calibrated_center}")
            
            # Check if face moved too far from center
            if self.calibrated_center:
                dx = abs(face_center[0] - self.calibrated_center[0])
                dy = abs(face_center[1] - self.calibrated_center[1])
                
                # Thresholds (pixels)
                x_threshold = 100
                y_threshold = 80
                
                if dx > x_threshold or dy > y_threshold:
                    is_centered = False
                
                # Draw calibration point and current position
                cv2.circle(frame, self.calibrated_center, 8, (255, 255, 0), -1)  # Yellow
                cv2.circle(frame, face_center, 8, (0, 255, 255), -1)  # Cyan
                cv2.line(frame, self.calibrated_center, face_center, (255, 255, 255), 2)
        
        # Determine if looking at screen
        is_looking_at_screen = smoothed_face and smoothed_eyes and is_centered
        
        return is_looking_at_screen, smoothed_face, smoothed_eyes, is_centered
    
    def update_statistics(self, is_studying):
        """Update time statistics"""
        current_time = time.time()
        elapsed = current_time - self.last_update
        
        if is_studying:
            self.study_time += elapsed
        else:
            self.away_time += elapsed
            
        self.last_update = current_time
    
    def play_alert(self):
        """Play alert sound"""
        if not self.is_alert_playing:
            self.alert_sound.play(-1)  # Loop indefinitely
            self.is_alert_playing = True
    
    def stop_alert(self):
        """Stop alert sound"""
        if self.is_alert_playing:
            self.alert_sound.stop()
            self.is_alert_playing = False
    
    def draw_status(self, frame, is_looking_at_screen, face_detected, eyes_detected, 
                    is_centered, time_away):
        """Draw status information on frame"""
        h, w = frame.shape[:2]
        
        # Determine status and color
        if not self.calibration_complete:
            status = f"CALIBRATING... {len(self.face_positions)}/30"
            color = (255, 255, 0)  # Yellow
        elif not face_detected:
            status = "NO FACE DETECTED"
            color = (0, 165, 255)  # Orange
        elif not eyes_detected:
            status = "EYES NOT DETECTED"
            color = (0, 100, 255)  # Light red
        elif not is_centered:
            status = "HEAD TURNED AWAY"
            color = (0, 0, 255)  # Red
        elif is_looking_at_screen:
            status = "STUDYING ✓"
            color = (0, 255, 0)  # Green
        else:
            status = f"LOOKING AWAY ({time_away:.1f}s)"
            color = (0, 0, 255)  # Red
        
        # Draw status bar at top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        cv2.putText(frame, status, (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 
                    1.3, color, 3)
        
        # Draw detection indicators
        indicator_y = 70
        face_color = (0, 255, 0) if face_detected else (0, 0, 255)
        eyes_color = (0, 255, 0) if eyes_detected else (0, 0, 255)
        pos_color = (0, 255, 0) if is_centered else (0, 0, 255)
        
        cv2.circle(frame, (15, indicator_y), 8, face_color, -1)
        cv2.putText(frame, "Face", (30, indicator_y + 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.circle(frame, (100, indicator_y), 8, eyes_color, -1)
        cv2.putText(frame, "Eyes", (115, indicator_y + 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.circle(frame, (185, indicator_y), 8, pos_color, -1)
        cv2.putText(frame, "Position", (200, indicator_y + 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw statistics at bottom
        stats_y = h - 90
        overlay_bottom = frame.copy()
        cv2.rectangle(overlay_bottom, (0, stats_y), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay_bottom, 0.7, frame, 0.3, 0, frame)
        
        study_mins = int(self.study_time // 60)
        study_secs = int(self.study_time % 60)
        away_mins = int(self.away_time // 60)
        away_secs = int(self.away_time % 60)
        
        cv2.putText(frame, f"Study Time: {study_mins:02d}:{study_secs:02d}", 
                    (15, stats_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Away Time: {away_mins:02d}:{away_secs:02d}", 
                    (15, stats_y + 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Calculate and show focus percentage
        total_time = self.study_time + self.away_time
        if total_time > 0:
            focus_pct = (self.study_time / total_time) * 100
            cv2.putText(frame, f"Focus: {focus_pct:.1f}%", 
                       (w - 200, stats_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, (255, 255, 0), 2)
        
        # Alert threshold progress bar
        if not is_looking_at_screen and self.calibration_complete:
            progress = min(time_away / self.alert_threshold, 1.0)
            bar_width = int(w * 0.8)
            bar_x = int(w * 0.1)
            bar_y = 100
            
            # Background
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 25), 
                         (50, 50, 50), -1)
            # Progress
            if progress > 0:
                cv2.rectangle(frame, (bar_x, bar_y), 
                            (bar_x + int(bar_width * progress), bar_y + 25), 
                            (0, 0, 255), -1)
            # Border
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 25), 
                         (255, 255, 255), 2)
            
            # Alert text
            alert_text = "ALERT!" if progress >= 1.0 else f"{time_away:.1f}s / {self.alert_threshold}s"
            cv2.putText(frame, alert_text, (bar_x + 10, bar_y + 18), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def run(self):
        """Main monitoring loop"""
        print("\n" + "="*70)
        print(" 📚 ROBUST STUDY MONITOR - Enhanced OpenCV Edition")
        print("="*70)
        print("\n✓ Optimized for LOW LIGHT conditions")
        print("✓ Multi-cascade face detection")
        print("✓ Adaptive brightness enhancement")
        print("✓ Position tracking with calibration")
        print("\n" + "-"*70)
        print("INSTRUCTIONS:")
        print("-"*70)
        print("1. Look at the screen for first 30 frames (calibration)")
        print("2. Press 'Q' to quit")
        print(f"3. Alert sounds after {self.alert_threshold} seconds of looking away")
        print("4. Indicators show: Face (detected), Eyes (detected), Position (centered)")
        print("="*70 + "\n")
        
        self.last_update = time.time()
        frame_count = 0
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                break
            
            frame_count += 1
            
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Enhance frame every frame for better detection
            enhanced_frame = self.enhance_frame(frame)
            
            # Detect attention
            is_looking_at_screen, face_detected, eyes_detected, is_centered = \
                self.detect_face_and_attention(enhanced_frame)
            
            # Track time away
            current_time = time.time()
            
            if not is_looking_at_screen and self.calibration_complete:
                if self.looking_away_start is None:
                    self.looking_away_start = current_time
                
                time_away = current_time - self.looking_away_start
                
                # Play alert if threshold exceeded
                if time_away >= self.alert_threshold:
                    self.play_alert()
            else:
                self.looking_away_start = None
                self.stop_alert()
                time_away = 0
            
            # Update statistics only after calibration
            if self.calibration_complete:
                self.update_statistics(is_looking_at_screen)
            
            # Draw status
            self.draw_status(enhanced_frame, is_looking_at_screen, face_detected, 
                           eyes_detected, is_centered, time_away)
            
            # Display
            cv2.imshow('Study Monitor - Press Q to quit', enhanced_frame)
            
            # Check for quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break
        
        # Cleanup
        self.stop_alert()
        self.cap.release()
        cv2.destroyAllWindows()
        
        # Print final statistics
        print("\n" + "="*70)
        print(" 📊 SESSION SUMMARY")
        print("="*70)
        print(f"Total Study Time:  {int(self.study_time // 60):02d}:{int(self.study_time % 60):02d}")
        print(f"Total Away Time:   {int(self.away_time // 60):02d}:{int(self.away_time % 60):02d}")
        
        total_time = self.study_time + self.away_time
        if total_time > 0:
            focus_percentage = (self.study_time / total_time) * 100
            print(f"Focus Percentage:  {focus_percentage:.1f}%")
            
            if focus_percentage >= 80:
                print("\n🌟 Excellent focus! Keep it up!")
            elif focus_percentage >= 60:
                print("\n👍 Good job! Room for improvement.")
            else:
                print("\n💪 Stay focused! You can do better!")
        
        print("="*70 + "\n")

if __name__ == "__main__":
    try:
        monitor = RobustStudyMonitor()
        monitor.run()
    except KeyboardInterrupt:
        print("\n\n⚠️  Monitor stopped by user (Ctrl+C)")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure opencv-python and pygame are installed:")
        print("   pip install opencv-python pygame")