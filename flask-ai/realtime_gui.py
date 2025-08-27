import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import cv2
import threading
import requests
import base64
import json
from PIL import Image, ImageTk
import time
from datetime import datetime
import io
import numpy as np

class RealtimeFrameDetectionGUI:
    """GUI untuk testing API frame realtime detection"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Realtime Frame Detection Tester")
        self.root.geometry("1400x900")
        
        # API Configuration
        self.api_url = "http://localhost:5001/api/detection/frame"
        self.is_running = False
        self.cap = None
        
        # Detection settings
        self.fast_mode = tk.BooleanVar(value=True)
        self.include_annotation = tk.BooleanVar(value=True)
        self.use_smart_processing = tk.BooleanVar(value=True)
        self.sensitivity_level = tk.StringVar(value="medium")
        
        # Statistics
        self.total_frames = 0
        self.detected_frames = 0
        self.total_objects = 0
        self.fps = 0
        self.last_detection_time = 0
        
        self.setup_ui()
        
    def setup_ui(self):
        """Setup user interface"""
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="Realtime Frame Detection Tester", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Left Panel - Controls
        self.setup_control_panel(main_frame)
        
        # Middle Panel - Video Display
        self.setup_video_panel(main_frame)
        
        # Right Panel - Results
        self.setup_results_panel(main_frame)
        
        # Bottom Panel - Logs
        self.setup_log_panel(main_frame)
        
        # Start periodic updates
        self.update_display()
        
    def setup_control_panel(self, parent):
        """Setup control panel"""
        control_frame = ttk.LabelFrame(parent, text="Controls", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), 
                          padx=(0, 10), pady=(0, 10))
        
        # API URL
        ttk.Label(control_frame, text="API URL:").grid(row=0, column=0, sticky=tk.W, pady=(0, 5))
        self.api_entry = ttk.Entry(control_frame, width=40)
        self.api_entry.insert(0, self.api_url)
        self.api_entry.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Detection Settings
        settings_frame = ttk.LabelFrame(control_frame, text="Detection Settings", padding="5")
        settings_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Checkbutton(settings_frame, text="Fast Mode", 
                       variable=self.fast_mode).grid(row=0, column=0, sticky=tk.W)
        ttk.Checkbutton(settings_frame, text="Include Annotation", 
                       variable=self.include_annotation).grid(row=1, column=0, sticky=tk.W)
        ttk.Checkbutton(settings_frame, text="Smart Processing", 
                       variable=self.use_smart_processing).grid(row=2, column=0, sticky=tk.W)
        
        # Sensitivity Level
        ttk.Label(settings_frame, text="Sensitivity:").grid(row=3, column=0, sticky=tk.W, pady=(5, 0))
        sensitivity_combo = ttk.Combobox(settings_frame, textvariable=self.sensitivity_level,
                                       values=["low", "medium", "high"], state="readonly", width=15)
        sensitivity_combo.grid(row=4, column=0, sticky=(tk.W, tk.E), pady=(2, 0))
        
        # Buttons
        button_frame = ttk.Frame(control_frame)
        button_frame.grid(row=3, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        self.start_button = ttk.Button(button_frame, text="Start Webcam", 
                                      command=self.start_webcam)
        self.start_button.grid(row=0, column=0, padx=(0, 5), pady=(0, 5))
        
        self.stop_button = ttk.Button(button_frame, text="Stop", 
                                     command=self.stop_capture, state="disabled")
        self.stop_button.grid(row=0, column=1, padx=(0, 5), pady=(0, 5))
        
        ttk.Button(button_frame, text="Upload Image", 
                  command=self.upload_image).grid(row=1, column=0, padx=(0, 5), pady=(0, 5))
        
        ttk.Button(button_frame, text="Test API", 
                  command=self.test_api).grid(row=1, column=1, padx=(0, 5), pady=(0, 5))
        
        # Statistics
        stats_frame = ttk.LabelFrame(control_frame, text="Statistics", padding="5")
        stats_frame.grid(row=4, column=0, sticky=(tk.W, tk.E), pady=(10, 0))
        
        self.stats_label = ttk.Label(stats_frame, text="", justify=tk.LEFT)
        self.stats_label.grid(row=0, column=0, sticky=tk.W)
        
    def setup_video_panel(self, parent):
        """Setup video display panel"""
        video_frame = ttk.LabelFrame(parent, text="Video Feed", padding="10")
        video_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), 
                        padx=(0, 10), pady=(0, 10))
        
        # Video display
        self.video_label = ttk.Label(video_frame, text="No video feed", 
                                    background="black", foreground="white")
        self.video_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        video_frame.columnconfigure(0, weight=1)
        video_frame.rowconfigure(0, weight=1)
        
    def setup_results_panel(self, parent):
        """Setup results panel"""
        results_frame = ttk.LabelFrame(parent, text="Detection Results", padding="10")
        results_frame.grid(row=1, column=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # Results display
        self.results_text = scrolledtext.ScrolledText(results_frame, width=40, height=20,
                                                     font=("Consolas", 9))
        self.results_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        results_frame.columnconfigure(0, weight=1)
        results_frame.rowconfigure(0, weight=1)
        
    def setup_log_panel(self, parent):
        """Setup log panel"""
        log_frame = ttk.LabelFrame(parent, text="Logs", padding="10")
        log_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), 
                      pady=(10, 0))
        
        # Log display
        self.log_text = scrolledtext.ScrolledText(log_frame, height=8,
                                                 font=("Consolas", 9))
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        
    def log_message(self, message, level="INFO"):
        """Add message to log"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {level}: {message}\n"
        
        self.log_text.insert(tk.END, log_entry)
        self.log_text.see(tk.END)
        
        # Keep only last 100 lines
        lines = self.log_text.get("1.0", tk.END).split("\n")
        if len(lines) > 100:
            self.log_text.delete("1.0", f"{len(lines)-100}.0")
    
    def start_webcam(self):
        """Start webcam capture"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Cannot access webcam")
                return
                
            self.is_running = True
            self.start_button.config(state="disabled")
            self.stop_button.config(state="normal")
            
            # Update API URL
            self.api_url = self.api_entry.get()
            
            # Reset statistics
            self.total_frames = 0
            self.detected_frames = 0
            self.total_objects = 0
            
            self.log_message("Webcam started")
            
            # Start capture thread
            threading.Thread(target=self.capture_frames, daemon=True).start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start webcam: {str(e)}")
            self.log_message(f"Webcam start failed: {str(e)}", "ERROR")
    
    def stop_capture(self):
        """Stop capture"""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
            
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        
        self.log_message("Capture stopped")
        
    def capture_frames(self):
        """Capture and process frames"""
        frame_count = 0
        start_time = time.time()
        
        while self.is_running:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    break
                    
                frame_count += 1
                self.total_frames += 1
                
                # Calculate FPS
                if frame_count % 10 == 0:
                    current_time = time.time()
                    self.fps = 10 / (current_time - start_time)
                    start_time = current_time
                
                # Process every 3rd frame to avoid overwhelming API
                if frame_count % 3 == 0:
                    threading.Thread(target=self.process_frame, 
                                   args=(frame,), daemon=True).start()
                    
                # Display frame
                self.display_frame(frame)
                
                time.sleep(0.033)  # ~30 FPS
                
            except Exception as e:
                self.log_message(f"Frame capture error: {str(e)}", "ERROR")
                break
    
    def process_frame(self, frame):
        """Process frame through API"""
        try:
            start_time = time.time()
            
            # Encode frame to base64
            _, buffer = cv2.imencode('.jpg', frame, 
                                   [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Prepare request data
            data = {
                "frame_base64": frame_base64,
                "filename": f"frame_{int(time.time())}.jpg",
                "fast_mode": self.fast_mode.get(),
                "include_annotation": self.include_annotation.get(),
                "use_smart_processing": self.use_smart_processing.get(),
                "sensitivity_level": self.sensitivity_level.get()
            }
            
            # Send request
            response = requests.post(self.api_url, json=data, timeout=10)
            
            processing_time = time.time() - start_time
            self.last_detection_time = processing_time
            
            if response.status_code == 200:
                result = response.json()
                self.handle_detection_result(result, processing_time)
            else:
                self.log_message(f"API error: {response.status_code} - {response.text}", "ERROR")
                
        except requests.exceptions.Timeout:
            self.log_message("API request timeout", "WARN")
        except Exception as e:
            self.log_message(f"Frame processing error: {str(e)}", "ERROR")
    
    def handle_detection_result(self, result, processing_time):
        """Handle detection result"""
        try:
            decision = result.get('final_decision', 'UNKNOWN')
            detected_defects = result.get('detected_defect_types', [])
            
            # Count objects
            frame_objects = 0
            defect_classification = result.get('defect_classification', {})
            if defect_classification:
                if 'defect_analysis' in defect_classification:
                    bboxes = defect_classification['defect_analysis'].get('bounding_boxes', {})
                else:
                    bboxes = defect_classification.get('bounding_boxes', {})
                
                for defect_type, boxes in bboxes.items():
                    if defect_type != 'background':
                        frame_objects += len(boxes)
            
            self.total_objects += frame_objects
            
            if decision == 'DEFECT':
                self.detected_frames += 1
                
            # Update results display
            self.update_results_display(result, processing_time, frame_objects)
            
            # Log significant detections
            if decision == 'DEFECT' and detected_defects:
                defect_list = ', '.join(detected_defects)
                self.log_message(f"DEFECT detected: {defect_list} ({frame_objects} objects)")
                
        except Exception as e:
            self.log_message(f"Result handling error: {str(e)}", "ERROR")
    
    def update_results_display(self, result, processing_time, frame_objects):
        """Update results display"""
        try:
            # Clear previous results
            self.results_text.delete(1.0, tk.END)
            
            # Format results
            decision = result.get('final_decision', 'UNKNOWN')
            detected_defects = result.get('detected_defect_types', [])
            anomaly_score = 0.0
            
            anomaly_detection = result.get('anomaly_detection', {})
            if anomaly_detection:
                anomaly_score = anomaly_detection.get('anomaly_score', 0.0)
            
            # Basic info
            self.results_text.insert(tk.END, f"DECISION: {decision}\n")
            self.results_text.insert(tk.END, f"Processing Time: {processing_time:.3f}s\n")
            self.results_text.insert(tk.END, f"Anomaly Score: {anomaly_score:.3f}\n")
            self.results_text.insert(tk.END, f"Objects Detected: {frame_objects}\n")
            self.results_text.insert(tk.END, "-" * 40 + "\n\n")
            
            # Detected defects
            if detected_defects:
                self.results_text.insert(tk.END, "DETECTED DEFECTS:\n")
                for defect in detected_defects:
                    self.results_text.insert(tk.END, f"• {defect.upper()}\n")
                self.results_text.insert(tk.END, "\n")
            
            # Multi-object details
            defect_classification = result.get('defect_classification', {})
            if defect_classification:
                if 'defect_analysis' in defect_classification:
                    bboxes = defect_classification['defect_analysis'].get('bounding_boxes', {})
                    stats = defect_classification['defect_analysis'].get('defect_statistics', {})
                else:
                    bboxes = defect_classification.get('bounding_boxes', {})
                    stats = defect_classification.get('defect_statistics', {})
                
                if bboxes:
                    self.results_text.insert(tk.END, "MULTI-OBJECT DETAILS:\n")
                    for defect_type, boxes in bboxes.items():
                        if defect_type == 'background':
                            continue
                            
                        self.results_text.insert(tk.END, f"\n{defect_type.upper()} ({len(boxes)} objects):\n")
                        
                        for i, bbox in enumerate(boxes):
                            obj_id = bbox.get('id', i + 1)
                            confidence = bbox.get('confidence', 0)
                            area_pct = bbox.get('area_percentage', 0)
                            x, y, w, h = bbox.get('x', 0), bbox.get('y', 0), bbox.get('width', 0), bbox.get('height', 0)
                            
                            self.results_text.insert(tk.END, 
                                f"  Object #{obj_id}: Conf={confidence:.3f}, Area={area_pct:.1f}%\n")
                            self.results_text.insert(tk.END, 
                                f"    Bbox: ({x},{y}) {w}x{h}\n")
            
            # Processing metadata
            if result.get('smart_processing_applied'):
                self.results_text.insert(tk.END, "\nSMART PROCESSING: Enabled\n")
            if result.get('frame_optimizations'):
                self.results_text.insert(tk.END, "FRAME OPTIMIZATIONS: Applied\n")
            if result.get('product_context_validated'):
                self.results_text.insert(tk.END, "PRODUCT VALIDATION: Applied\n")
                
        except Exception as e:
            self.log_message(f"Results display error: {str(e)}", "ERROR")
    
    def display_frame(self, frame):
        """Display frame in GUI"""
        try:
            # Resize frame for display
            height, width = frame.shape[:2]
            if width > 640:
                scale = 640 / width
                new_width = int(width * scale)
                new_height = int(height * scale)
                frame = cv2.resize(frame, (new_width, new_height))
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(frame_rgb)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(pil_image)
            
            # Update label
            self.video_label.configure(image=photo, text="")
            self.video_label.image = photo  # Keep reference
            
        except Exception as e:
            self.log_message(f"Display error: {str(e)}", "ERROR")
    
    def upload_image(self):
        """Upload and process single image"""
        try:
            file_path = filedialog.askopenfilename(
                title="Select Image",
                filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff")]
            )
            
            if not file_path:
                return
                
            self.log_message(f"Processing uploaded image: {file_path}")
            
            # Read and encode image
            with open(file_path, 'rb') as f:
                image_data = f.read()
                
            image_base64 = base64.b64encode(image_data).decode('utf-8')
            
            # Prepare request
            data = {
                "frame_base64": image_base64,
                "filename": file_path.split('/')[-1],
                "fast_mode": self.fast_mode.get(),
                "include_annotation": self.include_annotation.get(),
                "use_smart_processing": self.use_smart_processing.get(),
                "sensitivity_level": self.sensitivity_level.get()
            }
            
            # Update API URL
            self.api_url = self.api_entry.get()
            
            # Send request
            start_time = time.time()
            response = requests.post(self.api_url, json=data, timeout=30)
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                
                # Display uploaded image
                image = cv2.imread(file_path)
                if image is not None:
                    self.display_frame(image)
                
                # Handle result
                self.handle_detection_result(result, processing_time)
                self.log_message(f"Image processed successfully in {processing_time:.3f}s")
                
            else:
                messagebox.showerror("Error", f"API error: {response.status_code}")
                self.log_message(f"API error: {response.status_code} - {response.text}", "ERROR")
                
        except Exception as e:
            messagebox.showerror("Error", f"Upload failed: {str(e)}")
            self.log_message(f"Upload error: {str(e)}", "ERROR")
    
    def test_api(self):
        """Test API connectivity"""
        try:
            health_url = self.api_entry.get().replace('/frame', '/health')
            response = requests.get(health_url, timeout=5)
            
            if response.status_code == 200:
                messagebox.showinfo("Success", "API is accessible")
                self.log_message("API connectivity test passed")
            else:
                messagebox.showerror("Error", f"API returned: {response.status_code}")
                self.log_message(f"API test failed: {response.status_code}", "ERROR")
                
        except Exception as e:
            messagebox.showerror("Error", f"Cannot connect to API: {str(e)}")
            self.log_message(f"API test error: {str(e)}", "ERROR")
    
    def update_display(self):
        """Update statistics display"""
        try:
            detection_rate = (self.detected_frames / self.total_frames * 100) if self.total_frames > 0 else 0
            avg_objects = (self.total_objects / self.total_frames) if self.total_frames > 0 else 0
            
            stats_text = f"""Total Frames: {self.total_frames}
Detected Frames: {self.detected_frames} ({detection_rate:.1f}%)
Total Objects: {self.total_objects}
Avg Objects/Frame: {avg_objects:.1f}
Current FPS: {self.fps:.1f}
Last Process Time: {self.last_detection_time:.3f}s"""
            
            self.stats_label.config(text=stats_text)
            
        except Exception as e:
            pass  # Ignore display errors
        
        # Schedule next update
        self.root.after(1000, self.update_display)
    
    def on_closing(self):
        """Handle window closing"""
        self.stop_capture()
        self.root.destroy()


def main():
    """Main function"""
    root = tk.Tk()
    app = RealtimeFrameDetectionGUI(root)
    
    # Handle window closing
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start GUI
    root.mainloop()


if __name__ == "__main__":
    main()