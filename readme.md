# SmartAttend AI Pro - Face Recognition Attendance System

## 🎓 Overview

SmartAttend AI Pro is an advanced, real-time face recognition attendance system built with Python, Flask, and MediaPipe. 
## ✨ Key Features

### 🔧 Core Functionality
- **Real-time Face Registration** - Register new students with name, ID, and department
- **Automatic Face Recognition** - AI-powered identification of registered students
- **Smart Attendance Tracking** - Prevents duplicate entries (one attendance per day)
- **Unknown Face Detection** - Alerts for unregistered individuals
- **Live Camera Feed** - Real-time video processing with overlays

### 📊 Dashboard & Analytics
- **Professional Web Interface** - Modern, responsive design
- **Live Statistics** - Real-time attendance counts and accuracy metrics
- **Recognition Logs** - Detailed history of all recognition events
- **Student Management** - View all registered students
- **Data Export** - Export attendance data to CSV format

### 🔒 Security & Reliability
- **High Accuracy** - 85-95% recognition accuracy using MediaPipe
- **Cooldown Protection** - Prevents spam recognition (8-second intervals)
- **Confidence Scoring** - Shows recognition confidence levels
- **Persistent Storage** - Data saved to pickle files (no database required)
- **Error Handling** - Robust error management and recovery

## 🛠️ Prerequisites

### System Requirements
- **Operating System:** Windows 10/11, macOS, or Linux
- **Python:** Version 3.8 or higher
- **Webcam:** Built-in or external camera
- **RAM:** Minimum 4GB (8GB recommended)
- **Storage:** 500MB free space

### Hardware Requirements
- **Processor:** Intel i3 or equivalent (i5+ recommended)
- **Camera:** 720p resolution or higher
- **Internet:** Required for initial library downloads only

## 📦 Installation Guide

### Step 1: Clone or Download Project
```bash
# Create project directory
mkdir face-attendance-system
cd face-attendance-system
```

### Step 2: Set Up Python Environment
```bash
# Create virtual environment (recommended)
python -m venv attendance_env

# Activate virtual environment
# On Windows:
attendance_env\Scripts\activate
# On macOS/Linux:
source attendance_env/bin/activate
```

### Step 3: Install Required Libraries
```bash
# Install all required dependencies
pip install opencv-python mediapipe flask numpy pillow
```

**Library Details:**
- `opencv-python` - Camera handling and image processing
- `mediapipe` - Google's ML framework for face detection and mesh
- `flask` - Web framework for the dashboard interface
- `numpy` - Numerical computations and array operations
- `pillow` - Image processing utilities

### Step 4: Create Project Structure
```
face-attendance-system/
│
├── app.py                    # Main application file
├── templates/
│   └── final_index.html     # Web interface template
├── registered_students.pkl  # Auto-generated student database
└── README.md                # This guide
```

### Step 5: Add Project Files
1. **Create `app.py`** - Copy the main application code
2. **Create `templates/` folder**
3. **Create `templates/final_index.html`** - Copy the web interface code

## Running the Application

### Quick Start
```bash
# Navigate to project directory
cd face-attendance-system

# Activate virtual environment (if created)
# Windows:
attendance_env\Scripts\activate

# Run the application
python app.py
```

### Access the System
1. Open your web browser
2. Navigate to: `http://localhost:5000` or `http://127.0.0.1:5000`
3. Grant camera permissions when prompted
4. The system is now ready to use!