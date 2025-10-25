import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
import json
import os
from datetime import datetime
import pickle
import logging

app = Flask(__name__)

# Setup detailed logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# In-memory databases
REGISTERED_STUDENTS = {}
attendance_data = []
recognition_log = []
unknown_faces_log = []
system_alerts = []

# System stats
system_stats = {
    "total_faces_detected": 0,
    "successful_recognitions": 0,
    "unknown_faces": 0,
    "registered_students": 0,
    "multiple_face_warnings": 0,
    "system_start": datetime.now(),
    "blocked_attempts": 0,
    "false_recognitions_prevented": 0
}

class FixedUltraAccurateSystem:
    def __init__(self):
        # MediaPipe setup
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        
        # Separate thresholds for registration and recognition
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.6  # Lower for registration
        )
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6  # Lower for registration
        )
        
        # Camera setup
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # SEPARATE thresholds for registration vs recognition
        self.RECOGNITION_CONFIDENCE = 99.0  # 99% for attendance
        self.REGISTRATION_CONFIDENCE = 70.0  # 70% for registration (much more lenient)
        self.recognition_cooldown = 10
        
        # System state
        self.current_detections = []
        self.last_recognition_time = {}
        self.registration_mode = False
        self.registration_data = {}
        self.unknown_face_warning_time = {}
        
        # Load existing registrations
        self.load_registrations()
        logger.info("Fixed Ultra-Accurate System initialized - Registration: 70%, Recognition: 99%")
    
    def log_system_event(self, event_type, message, details=None):
        """Enhanced logging system"""
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'type': event_type,
            'message': message,
            'details': details or {}
        }
        
        if event_type == 'RECOGNITION':
            recognition_log.append(log_entry)
        elif event_type == 'UNKNOWN_FACE':
            unknown_faces_log.append(log_entry)
        elif event_type == 'SYSTEM_ALERT':
            system_alerts.append(log_entry)
        
        logger.info(f"[{event_type}] {message}")
    
    def save_registrations(self):
        """Save registered students to file"""
        try:
            with open('registered_students.pkl', 'wb') as f:
                pickle.dump(REGISTERED_STUDENTS, f)
            self.log_system_event('SYSTEM', f'Registrations saved: {len(REGISTERED_STUDENTS)} students')
        except Exception as e:
            self.log_system_event('ERROR', f'Error saving registrations: {e}')
    
    def load_registrations(self):
        """Load registered students from file"""
        try:
            if os.path.exists('registered_students.pkl'):
                with open('registered_students.pkl', 'rb') as f:
                    global REGISTERED_STUDENTS
                    REGISTERED_STUDENTS = pickle.load(f)
                    system_stats["registered_students"] = len(REGISTERED_STUDENTS)
                    self.log_system_event('SYSTEM', f'Loaded {len(REGISTERED_STUDENTS)} registered students')
        except Exception as e:
            self.log_system_event('ERROR', f'Error loading registrations: {e}')
    
    def extract_face_features(self, frame, face_box):
        """Extract facial features - same for both registration and recognition"""
        try:
            h, w, _ = frame.shape
            x = int(face_box.xmin * w)
            y = int(face_box.ymin * h)
            width = int(face_box.width * w)
            height = int(face_box.height * h)
            
            # More lenient size requirements for registration
            if width < 60 or height < 60:
                return None
            
            padding = max(20, min(width, height) // 6)
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(w, x + width + padding)
            y2 = min(h, y + height + padding)
            
            face_crop = frame[y1:y2, x1:x2]
            
            if face_crop.size == 0:
                return None
            
            face_crop = cv2.GaussianBlur(face_crop, (3, 3), 0)
            rgb_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            
            results = self.face_mesh.process(rgb_face)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]
                
                # Comprehensive facial landmarks
                key_points = []
                important_indices = [
                    1, 2, 5, 6, 9, 10, 151, 195, 197, 196, 3, 51, 48, 115, 131, 134, 102, 49, 220, 305,
                    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
                    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
                    61, 84, 17, 314, 405, 320, 307, 375, 321, 308, 324, 318,
                    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 95, 88, 178, 87, 14, 317
                ]
                
                for idx in important_indices:
                    if idx < len(landmarks.landmark):
                        point = landmarks.landmark[idx]
                        key_points.extend([point.x, point.y, point.z])
                
                gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
                
                features = key_points + [
                    np.mean(gray_face), np.std(gray_face), np.var(gray_face),
                    np.median(gray_face), np.percentile(gray_face, 25), np.percentile(gray_face, 75),
                    gray_face.shape[0] / gray_face.shape[1], np.sum(gray_face), np.min(gray_face), np.max(gray_face)
                ]
                
                hist = cv2.calcHist([gray_face], [0], None, [32], [0, 256])
                features.extend(hist.flatten()[:16])
                
                return np.array(features)
        
        except Exception as e:
            self.log_system_event('ERROR', f'Feature extraction error: {e}')
        
        return None
    
    def compare_faces(self, features1, features2, threshold=0.7):
        """Compare faces with adjustable threshold"""
        try:
            if features1 is None or features2 is None:
                return False, 0.0
            
            min_len = min(len(features1), len(features2))
            f1 = features1[:min_len]
            f2 = features2[:min_len]
            
            f1_norm = (f1 - np.mean(f1)) / (np.std(f1) + 1e-8)
            f2_norm = (f2 - np.mean(f2)) / (np.std(f2) + 1e-8)
            
            # Multiple similarity metrics
            correlation = np.corrcoef(f1_norm, f2_norm)[0, 1]
            if np.isnan(correlation):
                correlation = 0.0
            
            cosine_sim = np.dot(f1_norm, f2_norm) / (np.linalg.norm(f1_norm) * np.linalg.norm(f2_norm))
            if np.isnan(cosine_sim):
                cosine_sim = 0.0
            
            euclidean_dist = np.linalg.norm(f1_norm - f2_norm)
            euclidean_sim = 1 / (1 + euclidean_dist)
            
            manhattan_dist = np.sum(np.abs(f1_norm - f2_norm))
            manhattan_sim = 1 / (1 + manhattan_dist)
            
            # Weighted combination
            correlation_score = (correlation + 1) / 2
            cosine_score = (cosine_sim + 1) / 2
            
            final_similarity = (0.4 * correlation_score + 0.4 * cosine_score + 0.1 * euclidean_sim + 0.1 * manhattan_sim) * 100
            
            return final_similarity > (threshold * 100), final_similarity
        
        except Exception as e:
            self.log_system_event('ERROR', f'Face comparison error: {e}')
            return False, 0.0
    
    def register_student(self, name, student_id, branch):
        """Start registration mode - LENIENT for registration"""
        # Check if student ID already exists
        for student_data in REGISTERED_STUDENTS.values():
            if student_data['id'] == student_id:
                return False, f"Student ID {student_id} already registered"
        
        self.registration_mode = True
        self.registration_data = {
            'name': name,
            'id': student_id,
            'branch': branch,
            'attempts': 0,
            'max_attempts': 100,
            'feature_samples': [],
            'required_samples': 5  # Reduced for easier registration
        }
        
        self.log_system_event('REGISTRATION', f'LENIENT registration started for {name} (ID: {student_id})')
        return True, f'Registration started for {name}. Please look at the camera.'
    
    def capture_and_register_face(self, frame):
        """LENIENT face capture during registration"""
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_detection.process(rgb_frame)
            
            if not results.detections:
                self.registration_data['attempts'] += 1
                return False, f"No face detected. Look at camera. ({self.registration_data['attempts']}/{self.registration_data['max_attempts']})"
            
            if len(results.detections) > 1:
                return False, "Multiple faces detected. Only one person should be in frame."
            
            detection = results.detections[0]
            bbox = detection.location_data.relative_bounding_box
            
            # LENIENT quality check for registration
            detection_confidence = detection.score[0] if hasattr(detection, 'score') else 0.8
            if detection_confidence < 0.5:  # Much more lenient
                self.registration_data['attempts'] += 1
                return False, f"Face detection quality low. Try better lighting. ({self.registration_data['attempts']}/{self.registration_data['max_attempts']})"
            
            features = self.extract_face_features(frame, bbox)
            
            if features is not None and len(features) > 50:  # Lower requirement
                self.registration_data['feature_samples'].append(features)
                samples_collected = len(self.registration_data['feature_samples'])
                
                logger.info(f"Registration sample {samples_collected}/{self.registration_data['required_samples']} collected for {self.registration_data['name']}")
                
                if samples_collected >= self.registration_data['required_samples']:
                    # LENIENT consistency validation
                    consistency_score = self.validate_consistency(self.registration_data['feature_samples'])
                    
                    if consistency_score < 0.65:  # Much more lenient
                        self.registration_data['feature_samples'] = []
                        return False, f"Sample consistency low ({consistency_score:.1%}). Please maintain stable position and try again."
                    
                    # Average the feature samples
                    avg_features = np.mean(self.registration_data['feature_samples'], axis=0)
                    
                    # Generate unique ID
                    student_key = f"student_{len(REGISTERED_STUDENTS) + 1}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    
                    # Store student data
                    REGISTERED_STUDENTS[student_key] = {
                        'name': self.registration_data['name'],
                        'id': self.registration_data['id'],
                        'branch': self.registration_data['branch'],
                        'features': avg_features.tolist(),
                        'registered_at': datetime.now().isoformat(),
                        'sample_count': samples_collected,
                        'consistency_score': consistency_score
                    }
                    
                    self.save_registrations()
                    system_stats["registered_students"] = len(REGISTERED_STUDENTS)
                    
                    # Reset registration mode
                    self.registration_mode = False
                    reg_name = self.registration_data['name']
                    reg_id = self.registration_data['id']
                    self.registration_data = {}
                    
                    self.log_system_event('REGISTRATION', f'SUCCESSFUL registration: {reg_name} (ID: {reg_id})')
                    return True, f"✅ Successfully registered {reg_name}! You can now mark attendance."
                
                else:
                    return False, f"Sample {samples_collected}/{self.registration_data['required_samples']} captured. Hold steady..."
            
            self.registration_data['attempts'] += 1
            return False, f"Feature extraction failed. Improve lighting. ({self.registration_data['attempts']}/{self.registration_data['max_attempts']})"
        
        except Exception as e:
            self.log_system_event('ERROR', f'Registration capture error: {e}')
            self.registration_data['attempts'] += 1
            return False, f"Registration error: {e}"
        
        # Check timeout
        if self.registration_data['attempts'] >= self.registration_data['max_attempts']:
            self.registration_mode = False
            failed_name = self.registration_data['name']
            self.registration_data = {}
            self.log_system_event('REGISTRATION', f'Registration timeout for {failed_name}')
            return False, "Registration timeout. Please try again."
    
    def validate_consistency(self, feature_samples):
        """LENIENT consistency validation for registration"""
        try:
            if len(feature_samples) < 2:
                return 1.0
            
            similarities = []
            for i in range(len(feature_samples)):
                for j in range(i+1, len(feature_samples)):
                    is_match, similarity = self.compare_faces(
                        feature_samples[i], feature_samples[j], threshold=0.6  # Very lenient
                    )
                    similarities.append(similarity / 100.0)
            
            return np.mean(similarities) if similarities else 0.0
        
        except Exception as e:
            self.log_system_event('ERROR', f'Consistency validation error: {e}')
            return 0.0
    
    def ultra_strict_recognition(self, frame):
        """ULTRA-STRICT recognition - ONLY for attendance marking"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_frame)
        
        recognized_faces = []
        unknown_faces = []
        
        if not results.detections:
            return recognized_faces, unknown_faces, ""
        
        # Block multiple faces
        if len(results.detections) > 1:
            system_stats["multiple_face_warnings"] += 1
            return [], [], f"MULTIPLE FACES DETECTED ({len(results.detections)}) - Only one person allowed."
        
        detection = results.detections[0]
        bbox = detection.location_data.relative_bounding_box
        
        # STRICT quality check for recognition
        detection_confidence = detection.score[0] if hasattr(detection, 'score') else 0.8
        if detection_confidence < 0.8:  # Strict for recognition
            return [], [], f"Face quality too low for recognition ({detection_confidence:.2f})."
        
        current_features = self.extract_face_features(frame, bbox)
        
        if current_features is None:
            return [], [], "Feature extraction failed. Ensure good lighting."
        
        # Convert bbox to pixel coordinates
        h, w, _ = frame.shape
        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        width = int(bbox.width * w)
        height = int(bbox.height * h)
        location = (x, y, x + width, y + height)
        
        # ULTRA-STRICT comparison with registered students
        best_match = None
        best_confidence = 0
        best_student_key = None
        
        logger.debug(f"ULTRA-STRICT recognition: Comparing against {len(REGISTERED_STUDENTS)} registered students")
        
        for student_key, student_data in REGISTERED_STUDENTS.items():
            stored_features = np.array(student_data['features'])
            
            # Use ULTRA-STRICT threshold for recognition
            is_match, confidence = self.compare_faces(current_features, stored_features, threshold=0.99)
            
            logger.debug(f"Recognition comparison with {student_data['name']}: {confidence:.2f}% (Match: {is_match})")
            
            if is_match and confidence > best_confidence:
                best_match = student_data
                best_confidence = confidence
                best_student_key = student_key
        
        # ULTRA-STRICT: Only recognize if confidence >= 99%
        if best_match and best_confidence >= self.RECOGNITION_CONFIDENCE:
            logger.info(f"ULTRA-STRICT MATCH: {best_match['name']} with {best_confidence:.2f}% confidence")
            
            recognized_faces.append({
                'student_key': best_student_key,
                'name': best_match['name'],
                'id': best_match['id'],
                'branch': best_match['branch'],
                'confidence': best_confidence,
                'location': location
            })
            
            return recognized_faces, [], ""
        else:
            # Unknown face - BLOCK attendance
            system_stats["unknown_faces"] += 1
            
            unknown_faces.append({
                'location': location,
                'confidence': best_confidence,
                'face_id': f"unknown_{datetime.now().strftime('%H%M%S')}",
                'best_match_name': best_match['name'] if best_match else 'None'
            })
            
            self.log_system_event('UNKNOWN_FACE', 'Unknown face detected - ATTENDANCE BLOCKED', {
                'best_similarity': best_confidence,
                'best_match': best_match['name'] if best_match else 'None',
                'threshold_required': self.RECOGNITION_CONFIDENCE
            })
            
            return [], unknown_faces, ""
    
    def mark_attendance_strict(self, face_data):
        """STRICT attendance marking - only for verified registered students"""
        current_time = datetime.now()
        today = current_time.strftime("%Y-%m-%d")
        
        # CRITICAL: Verify student exists
        student_key = face_data.get('student_key')
        if not student_key or student_key not in REGISTERED_STUDENTS:
            self.log_system_event('SECURITY_BLOCK', f'CRITICAL: Attempted attendance for unregistered student: {face_data}')
            return False
        
        # CRITICAL: Verify ultra-high confidence
        confidence = face_data.get('confidence', 0)
        if confidence < self.RECOGNITION_CONFIDENCE:
            self.log_system_event('SECURITY_BLOCK', f'INSUFFICIENT CONFIDENCE: {confidence:.2f}% (Required: {self.RECOGNITION_CONFIDENCE}%)')
            return False
        
        # Check cooldown
        if (student_key in self.last_recognition_time and 
            (current_time - self.last_recognition_time[student_key]).seconds < self.recognition_cooldown):
            return False
        
        student_id = face_data['id']
        
        # Check if already marked today
        already_marked = any(
            record['id'] == student_id and record['date'] == today 
            for record in attendance_data
        )
        
        if already_marked:
            return False
        
        # Mark attendance
        attendance_record = {
            'name': face_data['name'],
            'id': face_data['id'],
            'branch': face_data['branch'],
            'time': current_time.strftime("%H:%M:%S"),
            'date': today,
            'confidence': f"{confidence:.2f}%",
            'status': 'Present',
            'method': 'Ultra-Strict AI Recognition (99% Confidence)',
            'verification': 'ULTRA_VERIFIED_REGISTERED_STUDENT'
        }
        
        attendance_data.append(attendance_record)
        system_stats["successful_recognitions"] += 1
        self.last_recognition_time[student_key] = current_time
        
        self.log_system_event('RECOGNITION', f'ATTENDANCE MARKED: {face_data["name"]} (ID: {student_id}) - {confidence:.2f}%')
        return True
    
    def generate_frames(self):
        """Main frame generation with separate registration/recognition logic"""
        frame_count = 0
        
        while True:
            success, frame = self.cap.read()
            if not success:
                break
            
            frame_count += 1
            
            if frame_count % 2 == 0:
                try:
                    self.current_detections = []
                    
                    if self.registration_mode:
                        # LENIENT REGISTRATION MODE
                        success, message = self.capture_and_register_face(frame)
                        
                        # Registration overlay
                        overlay_color = (0, 255, 0) if success else (0, 255, 255)
                        cv2.rectangle(frame, (50, 50), (frame.shape[1]-50, 200), overlay_color, -1)
                        cv2.putText(frame, "📝 REGISTRATION MODE (LENIENT)", (60, 85), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
                        cv2.putText(frame, f"Student: {self.registration_data['name']}", (60, 115), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                        cv2.putText(frame, f"ID: {self.registration_data['id']}", (60, 140), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                        cv2.putText(frame, message[:55], (60, 165), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                        
                        samples = len(self.registration_data.get('feature_samples', []))
                        required = self.registration_data.get('required_samples', 5)
                        cv2.putText(frame, f"Samples: {samples}/{required}", (60, 185), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                        
                        if success:
                            cv2.rectangle(frame, (50, 220), (frame.shape[1]-50, 300), (0, 255, 0), -1)
                            cv2.putText(frame, "✅ REGISTRATION SUCCESSFUL!", (60, 255), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
                            cv2.putText(frame, "Ready for ultra-strict attendance!", (60, 285), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    
                    else:
                        # ULTRA-STRICT RECOGNITION MODE
                        recognized_faces, unknown_faces, system_message = self.ultra_strict_recognition(frame)
                        current_time = datetime.now()
                        
                        # Handle system messages
                        if system_message:
                            if "MULTIPLE FACES" in system_message:
                                cv2.rectangle(frame, (50, 50), (frame.shape[1]-50, 150), (0, 0, 255), -1)
                                cv2.putText(frame, "🚫 MULTIPLE FACES DETECTED", (60, 85), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
                                cv2.putText(frame, "Only ONE person allowed at a time", (60, 115), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        
                        # Process recognized faces
                        for face_data in recognized_faces:
                            left, top, right, bottom = face_data['location']
                            student_key = face_data['student_key']
                            
                            attendance_marked = self.mark_attendance_strict(face_data)
                            
                            if attendance_marked:
                                # NEW ATTENDANCE MARKED
                                self.current_detections.append({
                                    'name': face_data['name'],
                                    'id': face_data['id'],
                                    'branch': face_data['branch'],
                                    'confidence': face_data['confidence'],
                                    'status': 'ATTENDANCE_MARKED',
                                    'type': 'ultra_verified_registered'
                                })
                                
                                # Green box for attendance marked
                                cv2.rectangle(frame, (left, top-60), (right, top), (0, 255, 0), -1)
                                cv2.putText(frame, f"✅ ATTENDANCE MARKED", (left+5, top-45), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                                cv2.putText(frame, f"{face_data['name']} ({face_data['id']})", (left+5, top-25), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                                cv2.putText(frame, f"Confidence: {face_data['confidence']:.2f}%", (left+5, top-8), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 4)
                            else:
                                # Already marked
                                self.current_detections.append({
                                    'name': face_data['name'],
                                    'id': face_data['id'],
                                    'branch': face_data['branch'],
                                    'confidence': face_data['confidence'],
                                    'status': 'ALREADY_MARKED_TODAY',
                                    'type': 'ultra_verified_registered'
                                })
                                
                                cv2.rectangle(frame, (left, top-40), (right, top), (0, 255, 255), -1)
                                cv2.putText(frame, f"✓ {face_data['name']} - Already Present", (left+5, top-25), 
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 255), 3)
                        
                        # Process unknown faces
                        for unknown_face in unknown_faces:
                            left, top, right, bottom = unknown_face['location']
                            
                            self.current_detections.append({
                                'name': 'UNKNOWN PERSON',
                                'id': 'NOT_REGISTERED',
                                'branch': 'N/A',
                                'confidence': unknown_face['confidence'],
                                'status': 'ACCESS_DENIED',
                                'type': 'unknown_unregistered'
                            })
                            
                            # Red box for unknown face
                            cv2.putText(frame, f"Similarity: {unknown_face['confidence']:.1f}%", (left+5, top-8), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 4)
                        
                        # Show warning for unknown faces
                        if unknown_faces:
                            warning_text = "🚫 ACCESS DENIED - REGISTRATION REQUIRED"
                            cv2.rectangle(frame, (50, frame.shape[0]-140), (frame.shape[1]-50, frame.shape[0]-50), (0, 0, 255), -1)
                            cv2.putText(frame, warning_text, (60, frame.shape[0]-115), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                            cv2.putText(frame, "Unknown person detected. Complete registration first.", (60, frame.shape[0]-90), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                            cv2.putText(frame, "Only registered students can mark attendance.", (60, frame.shape[0]-70), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    
                    # Add system overlay
                    self.add_system_overlay(frame)
                
                except Exception as e:
                    self.log_system_event('ERROR', f'Frame processing error: {e}')
                    cv2.rectangle(frame, (50, 50), (frame.shape[1]-50, 100), (0, 0, 255), -1)
                    cv2.putText(frame, f"SYSTEM ERROR: {str(e)[:40]}...", (60, 80), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    
    def add_system_overlay(self, frame):
        """Enhanced system information overlay"""
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (600, 160), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        total_detections = system_stats["successful_recognitions"] + system_stats["unknown_faces"]
        accuracy = (system_stats["successful_recognitions"] / total_detections * 100) if total_detections > 0 else 0
        
        registered_detected = len([d for d in self.current_detections if d['type'] in ['ultra_verified_registered']])
        unknown_detected = len([d for d in self.current_detections if d['type'] == 'unknown_unregistered'])
        
        # System info with separate thresholds
        cv2.putText(frame, f"🤖 FIXED ULTRA-ACCURATE SYSTEM", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"📊 Live: {registered_detected} Verified | {unknown_detected} Unknown", (20, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"🎯 Registered: {len(REGISTERED_STUDENTS)} | Today: {len(attendance_data)}", (20, 85), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"✅ Recognition: {accuracy:.1f}% | 🛡️ Unknown: {system_stats['unknown_faces']}", (20, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        mode_text = f"🔄 Mode: {'LENIENT REGISTRATION' if self.registration_mode else 'ULTRA-STRICT ATTENDANCE'}"
        threshold_text = f"Threshold: {self.REGISTRATION_CONFIDENCE if self.registration_mode else self.RECOGNITION_CONFIDENCE}%"
        cv2.putText(frame, f"{mode_text} | {threshold_text}", (20, 135), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

# Initialize fixed system
attendance_system = FixedUltraAccurateSystem()

# Flask Routes
@app.route('/')
def index():
    return render_template('final_index.html')

@app.route('/video_feed')
def video_feed():
    try:
        return Response(attendance_system.generate_frames(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')
    except Exception as e:
        logger.error(f"Video feed error: {e}")
        return Response("Video Feed Error", status=500)

@app.route('/register_student', methods=['POST'])
def register_student():
    try:
        data = request.json
        name = data.get('name', '').strip()
        student_id = data.get('id', '').strip()
        branch = data.get('branch', '').strip()
        
        if not all([name, student_id, branch]):
            return jsonify({'success': False, 'message': 'All fields are required'})
        
        if not all(c.isalpha() or c.isspace() for c in name):
            return jsonify({'success': False, 'message': 'Name must contain only letters and spaces'})
        
        if len(student_id) < 3:
            return jsonify({'success': False, 'message': 'Student ID must be at least 3 characters'})
        
        success, message = attendance_system.register_student(name, student_id, branch)
        return jsonify({'success': success, 'message': message})
        
    except Exception as e:
        logger.error(f"Registration error: {e}")
        return jsonify({'success': False, 'message': f'Registration failed: {e}'})

@app.route('/attendance')
def get_attendance():
    """Get attendance - only verified records"""
    try:
        verified_attendance = []
        for record in attendance_data:
            # Double-check record is for registered student
            student_exists = any(
                student_data['id'] == record['id'] 
                for student_data in REGISTERED_STUDENTS.values()
            )
            if student_exists:
                verified_attendance.append(record)
            else:
                attendance_system.log_system_event('SECURITY_BLOCK', f'Suspicious record: {record}')
        
        return jsonify(verified_attendance)
    except Exception as e:
        logger.error(f"Error fetching attendance: {e}")
        return jsonify([])

@app.route('/registered_students')
def get_registered_students():
    """Get registered students"""
    try:
        students = []
        for key, data in REGISTERED_STUDENTS.items():
            students.append({
                'name': data['name'],
                'id': data['id'],
                'branch': data['branch'],
                'registered_at': data['registered_at'],
                'sample_count': data.get('sample_count', 5),
                'consistency_score': f"{data.get('consistency_score', 0.0):.1%}"
            })
        return jsonify(students)
    except Exception as e:
        logger.error(f"Error fetching registered students: {e}")
        return jsonify([])

@app.route('/stats')
def get_stats():
    """Enhanced statistics"""
    try:
        total_detections = system_stats["successful_recognitions"] + system_stats["unknown_faces"]
        accuracy = (system_stats["successful_recognitions"] / total_detections * 100) if total_detections > 0 else 0
        
        today = datetime.now().strftime("%Y-%m-%d")
        today_attendance = [record for record in attendance_data if record['date'] == today]
        
        stats = {
            "total_present": len(today_attendance),
            "registered_students": len(REGISTERED_STUDENTS),
            "recognition_accuracy": round(accuracy, 1),
            "unknown_faces": system_stats["unknown_faces"],
            "successful_recognitions": system_stats["successful_recognitions"],
            "multiple_face_warnings": system_stats["multiple_face_warnings"],
            "system_uptime": str(datetime.now() - system_stats["system_start"]),
            "registration_threshold": attendance_system.REGISTRATION_CONFIDENCE,
            "recognition_threshold": attendance_system.RECOGNITION_CONFIDENCE,
            "system_status": "REGISTRATION" if attendance_system.registration_mode else "ACTIVE",
            "current_detections": len(attendance_system.current_detections),
            "verification_level": "DUAL_THRESHOLD_SYSTEM"
        }
        return jsonify(stats)
    except Exception as e:
        logger.error(f"Error fetching stats: {e}")
        return jsonify({})

@app.route('/recognition_log')
def get_recognition_log():
    """Recognition log"""
    try:
        return jsonify(recognition_log[-20:])
    except Exception as e:
        logger.error(f"Error fetching recognition log: {e}")
        return jsonify([])

@app.route('/current_detections')
def get_current_detections():
    """Current detections"""
    try:
        return jsonify(attendance_system.current_detections)
    except Exception as e:
        logger.error(f"Error fetching current detections: {e}")
        return jsonify([])

@app.route('/unknown_faces')
def get_unknown_faces():
    """Unknown faces log"""
    try:
        return jsonify(unknown_faces_log[-15:])
    except Exception as e:
        logger.error(f"Error fetching unknown faces: {e}")
        return jsonify([])

@app.route('/system_alerts')
def get_system_alerts():
    """System alerts"""
    try:
        current_alerts = []
        
        if attendance_system.registration_mode:
            current_alerts.append({
                'timestamp': datetime.now().isoformat(),
                'message': f'LENIENT registration active for {attendance_system.registration_data.get("name", "student")}',
                'type': 'info'
            })
        
        return jsonify(current_alerts + system_alerts[-10:])
    except Exception as e:
        logger.error(f"Error fetching system alerts: {e}")
        return jsonify([])

@app.route('/reset_system', methods=['POST'])
def reset_system():
    """Reset system state"""
    try:
        attendance_system.registration_mode = False
        attendance_system.registration_data = {}
        attendance_system.current_detections = []
        attendance_system.last_recognition_time = {}
        attendance_system.unknown_face_warning_time = {}
        
        system_alerts.append({
            'timestamp': datetime.now().isoformat(),
            'message': 'System reset completed - Ready for operation',
            'type': 'success'
        })
        
        logger.info("System reset completed")
        return jsonify({'success': True, 'message': 'System reset successfully'})
        
    except Exception as e:
        logger.error(f"System reset error: {e}")
        return jsonify({'success': False, 'message': f'Reset failed: {e}'})

@app.route('/system_health')
def get_system_health():
    """System health check"""
    try:
        health_status = {
            'status': 'HEALTHY',
            'camera_connected': attendance_system.cap.isOpened(),
            'registered_students': len(REGISTERED_STUDENTS),
            'attendance_records': len(attendance_data),
            'registration_threshold': attendance_system.REGISTRATION_CONFIDENCE,
            'recognition_threshold': attendance_system.RECOGNITION_CONFIDENCE,
            'system_version': 'FIXED_DUAL_THRESHOLD_V1',
            'uptime': str(datetime.now() - system_stats["system_start"]),
            'registration_active': attendance_system.registration_mode,
            'last_updated': datetime.now().isoformat()
        }
        
        if not health_status['camera_connected']:
            health_status['status'] = 'WARNING'
            health_status['issues'] = ['Camera not connected']
        
        return jsonify(health_status)
    except Exception as e:
        logger.error(f"System health error: {e}")
        return jsonify({'status': 'ERROR', 'error': str(e)})

if __name__ == '__main__':
    logger.info("🚀 Fixed Ultra-Accurate SmartAttend System Starting...")
    print("=" * 80)
    print("🤖 FIXED ULTRA-ACCURATE SMARTATTEND SYSTEM")
    print("=" * 80)
    print("✅ DUAL THRESHOLD SYSTEM:")
    print(f"   📝 REGISTRATION: {attendance_system.REGISTRATION_CONFIDENCE}% confidence (LENIENT)")
    print(f"   🎯 RECOGNITION: {attendance_system.RECOGNITION_CONFIDENCE}% confidence (ULTRA-STRICT)")
    print("=" * 80)
    print("📋 HOW IT WORKS:")
    print("1. REGISTRATION MODE: Uses 70% threshold - Easy to register")
    print("2. RECOGNITION MODE: Uses 99% threshold - Ultra-strict attendance")
    print("3. Only registered students with 99%+ confidence mark attendance")
    print("4. Unknown faces are blocked from attendance marking")
    print("5. Separate logic ensures registration works while keeping recognition strict")
    print("=" * 80)
    print("🛡️ SECURITY FEATURES:")
    print("• Registration: Lenient 70% threshold for easy enrollment")
    print("• Recognition: Ultra-strict 99% threshold for attendance")
    print("• Complete unknown face blocking during recognition")
    print("• Verified attendance records only for registered students")
    print("• Comprehensive logging and security monitoring")
    print("=" * 80)
    print("🌐 Access the system at: http://localhost:5000")
    print("=" * 80)
    
    app.run(debug=True, host='0.0.0.0', port=5000)