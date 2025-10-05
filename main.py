import cv2
import numpy as np
import pytesseract
import re
from collections import deque
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import os
import time

# Set Tesseract path
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

class AdvancedLPR:
    def __init__(self):
        # Configuration
        self.min_plate_width = 80
        self.min_plate_height = 30
        self.max_plate_width = 300
        self.max_plate_height = 100
        self.plate_aspect_ratio = (3.0, 6.0)  # Typical license plate aspect ratio range
        
        # Tracking and smoothing
        self.plate_history = deque(maxlen=10)
        self.last_detection_time = 0
        self.detection_cooldown = 2  # seconds
        
        # Initialize ANPR cascade if available
        self.anpr_cascade = None
        cascade_path = 'haarcascade_russian_plate_number.xml'
        if os.path.exists(cascade_path):
            self.anpr_cascade = cv2.CascadeClassifier(cascade_path)
        
        # Debug settings
        self.debug_mode = False
        self.save_images = False
        self.image_counter = 0

    def set_debug_mode(self, enabled):
        self.debug_mode = enabled

    def preprocess_image(self, image):
        """Enhance image for better plate detection"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Adaptive thresholding
        adaptive = cv2.adaptiveThreshold(
            gray, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2)
        
        # Edge detection
        edged = cv2.Canny(adaptive, 50, 150)
        
        # Morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morphed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)
        
        return morphed

    def detect_plates(self, image):
        """Detect potential license plate regions"""
        plates = []
        
        # Method 1: Use ANPR cascade if available
        if self.anpr_cascade:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detected = self.anpr_cascade.detectMultiScale(
                gray, scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(self.min_plate_width, self.min_plate_height),
                flags=cv2.CASCADE_SCALE_IMAGE)
            
            for (x, y, w, h) in detected:
                plates.append((x, y, w, h))
        
        # Method 2: Contour-based detection
        preprocessed = self.preprocess_image(image)
        cnts, _ = cv2.findContours(preprocessed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if cnts:
            # Sort contours by area in descending order
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]  # Get top 10 largest contours
            
            for c in cnts:
                (x, y, w, h) = cv2.boundingRect(c)
                aspect_ratio = w / float(h)
                
                # Check if contour could be a license plate
                if (w >= self.min_plate_width and h >= self.min_plate_height and 
                    w <= self.max_plate_width and h <= self.max_plate_height and
                    self.plate_aspect_ratio[0] <= aspect_ratio <= self.plate_aspect_ratio[1]):
                    
                    plates.append((x, y, w, h))
        
        # Method 3: MSER regions for text-like areas
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mser = cv2.MSER_create()
        regions, _ = mser.detectRegions(gray)
        
        for region in regions:
            x, y, w, h = cv2.boundingRect(region.reshape(-1, 1, 2))
            aspect_ratio = w / float(h)
            
            if (w >= self.min_plate_width and h >= self.min_plate_height and 
                w <= self.max_plate_width and h <= self.max_plate_height and
                self.plate_aspect_ratio[0] <= aspect_ratio <= self.plate_aspect_ratio[1]):
                
                plates.append((x, y, w, h))
        
        # Cluster nearby detections using DBSCAN
        if len(plates) > 1:
            plates_array = np.array(plates)
            clustering = DBSCAN(eps=50, min_samples=1).fit(plates_array[:, :2])
            
            clustered_plates = []
            for label in set(clustering.labels_):
                cluster = plates_array[clustering.labels_ == label]
                x = np.min(cluster[:, 0])
                y = np.min(cluster[:, 1])
                w = np.max(cluster[:, 0] + cluster[:, 2]) - x
                h = np.max(cluster[:, 1] + cluster[:, 3]) - y
                clustered_plates.append((x, y, w, h))
            
            plates = clustered_plates
        
        return plates

    def extract_plate_image(self, image, plate_rect):
        """Extract and preprocess the plate region"""
        x, y, w, h = plate_rect
        
        # Add padding
        padding_x = int(w * 0.15)  # Increased padding
        padding_y = int(h * 0.15)
        x = max(0, x - padding_x)
        y = max(0, y - padding_y)
        w = min(image.shape[1] - x, w + 2 * padding_x)
        h = min(image.shape[0] - y, h + 2 * padding_y)
        
        plate_img = image[y:y+h, x:x+w]
        
        # Enhance plate image
        plate_gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        
        # Apply bilateral filter to reduce noise while preserving edges
        plate_gray = cv2.bilateralFilter(plate_gray, 11, 17, 17)
        
        # Increase contrast
        plate_gray = cv2.equalizeHist(plate_gray)
        
        # Binarization with Otsu's method
        _, plate_bin = cv2.threshold(plate_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        plate_bin = cv2.morphologyEx(plate_bin, cv2.MORPH_OPEN, kernel)
        
        # Ensure white text on black background
        if cv2.countNonZero(plate_bin) > (plate_bin.size / 2):
            plate_bin = cv2.bitwise_not(plate_bin)
        
        return plate_bin, (x, y, w, h)

    def recognize_plate_text(self, plate_img):
        """Recognize text from plate image using multiple methods"""
        # Method 1: Tesseract OCR with different configurations
        tess_configs = [
            '--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -c tessedit_do_invert=0',
            '--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -c tessedit_do_invert=0',
            '--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -c tessedit_do_invert=0',
            '--oem 3 --psm 13 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -c tessedit_do_invert=0'
        ]
        
        # Try both original and inverted image
        images_to_try = [
            plate_img,
            cv2.bitwise_not(plate_img)
        ]
        
        all_texts = []
        for img in images_to_try:
            for config in tess_configs:
                # Resize image for better OCR
                img_resized = cv2.resize(img, (0, 0), fx=2, fy=2)
                text = pytesseract.image_to_string(img_resized, config=config)
                clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
                if clean_text:
                    all_texts.append(clean_text)
        
        # Method 2: Contour-based character segmentation
        char_text = self.recognize_by_character_segmentation(plate_img)
        if char_text:
            all_texts.append(char_text)
        
        if not all_texts:
            return ""
        
        # Count occurrences of each text
        text_counts = {}
        for text in all_texts:
            text_counts[text] = text_counts.get(text, 0) + 1
        
        # Get the most common text
        most_common = max(text_counts.items(), key=lambda x: x[1])[0]
        
        return most_common

    def recognize_by_character_segmentation(self, plate_img):
        """Character-by-character segmentation approach"""
        # Find contours of potential characters
        cnts, _ = cv2.findContours(plate_img.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not cnts:
            return ""
        
        # Filter and sort contours
        char_cnts = []
        for c in cnts:
            (x, y, w, h) = cv2.boundingRect(c)
            aspect_ratio = w / float(h)
            solidity = cv2.contourArea(c) / float(w * h)
            
            # Character-like properties
            if (w >= 5 and h >= 15 and 
                0.2 <= aspect_ratio <= 1.0 and 
                solidity > 0.1):
                char_cnts.append((x, c))
        
        if not char_cnts:
            return ""
        
        # Sort contours left-to-right
        char_cnts.sort(key=lambda x: x[0])
        char_cnts = [c for _, c in char_cnts]
        
        # Extract each character
        chars = []
        for c in char_cnts:
            (x, y, w, h) = cv2.boundingRect(c)
            char_img = plate_img[y:y+h, x:x+w]
            
            # Resize and enhance character
            char_img = cv2.resize(char_img, (20, 40))
            char_img = cv2.threshold(char_img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
            
            # Recognize using Tesseract
            char = pytesseract.image_to_string(
                char_img, 
                config='--oem 3 --psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
            
            if char.strip():
                chars.append(char.strip()[0])
        
        return "".join(chars)

    def validate_plate_text(self, text):
        """Validate and format recognized plate text"""
        # Remove all non-alphanumeric characters
        clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Common plate patterns (customize for your country)
        patterns = [
            r'^[A-Z]{2}\d{2}[A-Z]{2}$',  # AB12CD
            r'^[A-Z]{3}\d{3}$',           # ABC123
            r'^\d{4}[A-Z]{2}$',           # 1234AB
            r'^[A-Z]\d{3}[A-Z]{3}$',      # A123BCD
            r'^\d{3}[A-Z]{2}\d{3}$',      # 123AB456
        ]
        
        # Check if text matches any pattern
        for pattern in patterns:
            if re.match(pattern, clean_text):
                return clean_text
        
        # If no match but reasonable length, return anyway
        if 5 <= len(clean_text) <= 8:
            return clean_text
        
        return ""

    def temporal_smoothing(self, current_plate):
        """Apply temporal smoothing to plate recognition results"""
        self.plate_history.append(current_plate)
        
        # If cooldown active, return last good detection
        if time.time() - self.last_detection_time < self.detection_cooldown:
            return self.plate_history[-1] if self.plate_history else ""
        
        # Get most frequent plate in history
        if self.plate_history:
            plate_counts = {}
            for plate in self.plate_history:
                if plate:
                    plate_counts[plate] = plate_counts.get(plate, 0) + 1
            
            if plate_counts:
                best_plate = max(plate_counts.items(), key=lambda x: x[1])[0]
                
                # Only return if we have consistent detections
                if plate_counts[best_plate] > len(self.plate_history) / 2:
                    self.last_detection_time = time.time()
                    return best_plate
        
        return ""

    def process_frame(self, frame):
        """Process a single frame for license plate recognition"""
        # Detect potential plates
        plates = self.detect_plates(frame)
        
        best_plate = ""
        best_rect = None
        best_plate_img = None
        
        for plate_rect in plates:
            # Extract and preprocess plate image
            plate_img, rect = self.extract_plate_image(frame, plate_rect)
            
            # Recognize text
            raw_text = self.recognize_plate_text(plate_img)
            plate_text = self.validate_plate_text(raw_text)
            
            if plate_text:
                # Update best plate (longest valid text)
                if len(plate_text) > len(best_plate):
                    best_plate = plate_text
                    best_rect = rect
                    best_plate_img = plate_img
                
                if self.debug_mode:
                    print(f"Found potential plate: {plate_text}")
        
        # Apply temporal smoothing
        if best_plate:
            best_plate = self.temporal_smoothing(best_plate)
            
            if self.debug_mode and best_plate_img is not None:
                self.display_debug_info(frame, best_plate_img, best_rect, best_plate)
        
        return best_plate, best_rect

    def display_debug_info(self, frame, plate_img, plate_rect, plate_text):
        """Save debug information when in debug mode"""
        x, y, w, h = plate_rect
        
        # Draw rectangle around plate
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Display plate text
        cv2.putText(frame, plate_text, (x, y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        if self.save_images:
            # Convert binary image to BGR for saving
            plate_img_display = cv2.cvtColor(plate_img, cv2.COLOR_GRAY2BGR)
            cv2.imwrite(f"debug_plate_{self.image_counter}.jpg", plate_img_display)
            cv2.imwrite(f"debug_frame_{self.image_counter}.jpg", frame)
            print(f"Saved debug images: debug_plate_{self.image_counter}.jpg and debug_frame_{self.image_counter}.jpg")
            self.image_counter += 1

    def process_video(self, video_path, output_path=None):
        """Process a video file for license plates"""
        cap = cv2.VideoCapture(video_path)
        
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_path, fourcc, 20.0, 
                                 (int(cap.get(3)), int(cap.get(4))))
        
        frame_count = 0
        plates_found = set()
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Skip frames for performance (process every 3rd frame)
            if frame_count % 3 != 0:
                continue
            
            # Process frame
            plate_text, plate_rect = self.process_frame(frame)
            
            if plate_text and plate_rect:
                plates_found.add(plate_text)
                x, y, w, h = plate_rect
                
                # Draw rectangle and text
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, plate_text, (x, y - 10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('License Plate Recognition', frame)
            
            # Write to output video
            if output_path:
                out.write(frame)
            
            # Exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()
        
        print(f"Found {len(plates_found)} unique plates:")
        for plate in plates_found:
            print(plate)

# Example usage
if __name__ == "__main__":
    # Initialize license plate recognition
    lpr = AdvancedLPR()
    lpr.set_debug_mode(True)
    lpr.save_images = True
    
    # Test cases with different license plate formats
    test_cases = [
        ("ABC123", "Standard format"),
        ("XY45PQ", "Two letters, two numbers, two letters"),
        ("123ABC", "Three numbers, three letters"),
        ("AB12CD", "Two letters, two numbers, two letters"),
        ("9999XX", "Four numbers, two letters")
    ]
    
    for idx, (plate_text, desc) in enumerate(test_cases):
        print(f"\nTest Case {idx + 1}: {desc}")
        print(f"Expected plate: {plate_text}")
        
        # Create a white background
        image = np.ones((600, 800, 3), dtype=np.uint8) * 255
        
        # Draw a car-like shape (gray)
        cv2.rectangle(image, (200, 300), (600, 400), (120, 120, 120), -1)  # Car body
        cv2.rectangle(image, (250, 250), (550, 300), (120, 120, 120), -1)  # Car top
        
        # Draw a license plate with different styles
        plate_x, plate_y = 300, 320
        plate_w, plate_h = 200, 50
        
        # Add some random variation to plate position and size
        plate_x += np.random.randint(-20, 20)
        plate_y += np.random.randint(-10, 10)
        plate_w += np.random.randint(-20, 20)
        plate_h += np.random.randint(-5, 5)
        
        # Draw plate background (black)
        cv2.rectangle(image, (plate_x, plate_y), 
                     (plate_x + plate_w, plate_y + plate_h), (0, 0, 0), -1)
        
        # Add border to plate (white)
        cv2.rectangle(image, (plate_x-2, plate_y-2), 
                     (plate_x + plate_w+2, plate_y + plate_h+2), (255, 255, 255), 1)
        
        # Add text to the plate
        text_x = plate_x + plate_w // 6
        text_y = plate_y + plate_h * 2 // 3
        cv2.putText(image, plate_text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        
        # Save input image
        input_path = f'input_car_{idx+1}.jpg'
        cv2.imwrite(input_path, image)
        print(f"Created test image: {input_path}")
        
        # Process image
        detected_text, plate_rect = lpr.process_frame(image)
        print(f"Detected plate: {detected_text}")
        
        # Calculate accuracy
        if detected_text:
            accuracy = sum(a == b for a, b in zip(detected_text, plate_text)) / max(len(detected_text), len(plate_text))
            print(f"Character accuracy: {accuracy*100:.1f}%")
        else:
            print("No plate detected!")
        
        # Draw result on image
        if plate_rect:
            x, y, w, h = plate_rect
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(image, detected_text, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Save output image
        output_path = f'output_car_{idx+1}.jpg'
        cv2.imwrite(output_path, image)
        print(f"Saved result image: {output_path}")
    
    print("\nTest Summary:")
    print("=" * 50)