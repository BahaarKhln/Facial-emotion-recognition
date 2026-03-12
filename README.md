# Real-Time Facial Expression Recognition

A deep learning-powered application that recognizes human emotions in real-time using webcam video. The system detects faces and classifies facial expressions into four emotional categories with confidence scores displayed live.

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)

## Overview

This project demonstrates the practical application of computer vision and deep learning for emotion recognition. It combines traditional computer vision techniques (Haar Cascade face detection) with modern deep learning (Convolutional Neural Networks) to create an interactive, real-time emotion recognition system.

## Features

✓ **Real-time emotion detection** from live webcam feed  
✓ **4 emotion classes**: Angry, Happy, Neutral, Sad  
✓ **Confidence scores** displayed for each prediction  
✓ **Multi-face detection** - analyzes multiple faces simultaneously  
✓ **Fast processing** - 20-30 FPS on standard hardware  
✓ **Visual feedback** - bounding boxes and emotion labels overlay  

## Demo

The application:
1. Captures video from your webcam
2. Detects all visible faces in each frame
3. Extracts and preprocesses each face
4. Predicts the emotion using a trained CNN
5. Displays results with green bounding boxes and emotion labels

## Tech Stack

### Core Libraries
- **Python 3.7+** - Programming language
- **TensorFlow/Keras** - Deep learning framework for model inference
- **OpenCV (cv2)** - Computer vision library for face detection and image processing
- **NumPy** - Numerical operations and array manipulation

### Algorithms
- **Haar Cascade Classifier** - Fast frontal face detection
- **Convolutional Neural Network (CNN)** - Deep learning model for emotion classification
- **Softmax Activation** - Probability distribution over emotion classes

## Model Architecture

### Pre-trained CNN Model (`expression_model.h5`)

**Input Specifications:**
- Shape: (48, 48, 1) - 48×48 grayscale images
- Data type: float32
- Value range: [0.0, 1.0] (normalized)

**Architecture:**
- Convolutional layers for feature extraction
- Pooling layers for dimension reduction
- Fully connected layers for classification
- Softmax output layer (4 classes)

**Output:**
- 4 probability values (one per emotion class)
- Classes: [Angry, Happy, Neutral, Sad]

**Training:**
- Trained on facial expression datasets (e.g., FER-2013)
- Thousands of labeled facial expression images
- Optimized for real-time inference

## Installation

### Prerequisites

Ensure you have Python 3.7 or higher installed on your system.

### Step 1: Clone or Download

```bash
cd /path/to/your/directory
```

### Step 2: Install Dependencies

```bash
pip install opencv-python numpy tensorflow
```

Or install from requirements:

```bash
pip install -r requirements.txt
```

**Requirements.txt:**
```
opencv-python>=4.5.0
numpy>=1.19.0
tensorflow>=2.4.0
```

### Step 3: Verify Model File

Ensure `expression_model.h5` is in the project directory:
```
cv/
├── expression_model.h5  ← Model file must be here
├── FE.ipynb
├── Webcam_Application.ipynb
└── README.md
```

## Usage

### Option 1: Jupyter Notebook (Recommended)

1. **Launch Jupyter:**
   ```bash
   jupyter notebook
   ```

2. **Open either notebook:**
   - `FE.ipynb` - Concise implementation
   - `Webcam_Application.ipynb` - Detailed implementation with extensive documentation

3. **Run all cells** or execute step-by-step

4. **Exit:** Press 'q' key to quit the application

### Option 2: Python Script

Create a Python script with the code from the notebooks:

```bash
python facial_expression_recognition.py
```

### Controls

- **'q' key** - Quit the application
- **ESC key** - Alternative exit (may vary by system)

## Project Structure

```
cv/
├── FE.ipynb                      # Main implementation notebook
├── Webcam_Application.ipynb      # Detailed version with extensive documentation
├── expression_model.h5           # Pre-trained CNN model (48x48 grayscale input)
└── README.md                     # This file
```

### File Descriptions

- **FE.ipynb**: Clean implementation with concise explanations
- **Webcam_Application.ipynb**: In-depth version with detailed pipeline documentation
- **expression_model.h5**: Pre-trained Keras model for emotion classification
- **README.md**: Project documentation

## How It Works

### Pipeline Overview

```
Webcam → Frame Capture → Grayscale Conversion → Face Detection
    ↓
Emotion Prediction ← Normalization ← Resizing ← ROI Extraction
    ↓
Display Result (Bounding Box + Label + Confidence)
```

### Step-by-Step Process

#### 1. Video Capture
- Opens webcam using OpenCV's `VideoCapture(0)`
- Reads frames continuously in a loop

#### 2. Face Detection
- Converts frame to grayscale (required for Haar Cascade)
- Uses Haar Cascade classifier to detect frontal faces
- Returns bounding box coordinates: (x, y, width, height)

**Parameters:**
- `scaleFactor=1.3`: Image pyramid scaling factor
- `minNeighbors=5`: Minimum detections to confirm a face

#### 3. Face Preprocessing
For each detected face:

a) **Extract ROI** (Region of Interest)
   - Crop face region from frame

b) **Resize to 48×48**
   - Standard input size for the CNN model
   - Uses interpolation to preserve features

c) **Normalize**
   - Convert pixel values: [0, 255] → [0.0, 1.0]
   - Formula: `pixel / 255.0`

d) **Reshape**
   - Add batch dimension: (48, 48) → (1, 48, 48)
   - Add channel dimension: (1, 48, 48) → (1, 48, 48, 1)

#### 4. Emotion Prediction
- Feed preprocessed face to CNN model
- Model outputs 4 probability values
- `argmax()` selects the emotion with highest probability
- `max()` extracts confidence score

**Example:**
```python
predictions = [0.05, 0.82, 0.08, 0.05]  # [Angry, Happy, Neutral, Sad]
emotion = "Happy"  # Index 1 has highest value
confidence = 0.82  # 82% confident
```

#### 5. Visualization
- Draw green rectangle around face
- Display emotion label and confidence above face
- Update display in real-time

## Performance

### Speed Metrics

| Component | Time (ms) | Notes |
|-----------|-----------|-------|
| Face Detection | 10-30 | Haar Cascade (per frame) |
| Preprocessing | 1-5 | Resize & normalize |
| Model Inference | 5-20 | CNN prediction (per face) |
| Display | 5-10 | Drawing & rendering |
| **Total Latency** | **20-50** | Real-time performance |

### Frame Rate
- **Target:** 20-30 FPS
- **Hardware dependent:** CPU vs GPU acceleration
- **Scales with:** Number of faces detected

## Requirements

### Hardware
- **Webcam**: Built-in or external camera
- **RAM**: Minimum 4GB (8GB recommended)
- **Processor**: Multi-core CPU (GPU optional but beneficial)

### Software
- **OS**: Windows, macOS, or Linux
- **Python**: 3.7 or higher
- **Camera permissions**: Enabled for the application

### Libraries
```
opencv-python  # Computer vision and video processing
numpy          # Array operations
tensorflow     # Deep learning framework
```

## Troubleshooting

### Common Issues

**Problem: Webcam won't open**
- **Solution**: Check camera permissions in system settings
- **Check**: Ensure no other application is using the webcam
- **macOS**: System Preferences → Security & Privacy → Camera

**Problem: No faces detected**
- **Solution**: Ensure good lighting conditions
- **Fix**: Face the camera directly (frontal view works best)
- **Adjust**: Move closer or farther from camera

**Problem: Low confidence scores**
- **Cause**: Model trained on specific datasets
- **Solution**: Clear facial expressions work better
- **Note**: Neutral faces may have lower confidence

**Problem: Model file not found**
- **Error**: `OSError: Unable to open file`
- **Solution**: Verify `expression_model.h5` is in the same directory
- **Check**: File path is correct in the code

**Problem: Import errors**
- **Solution**: Install missing libraries
  ```bash
  pip install opencv-python numpy tensorflow
  ```

**Problem: Slow performance**
- **Solution**: Reduce video resolution
- **Alternative**: Decrease `scaleFactor` in face detection
- **Optimization**: Use GPU acceleration with TensorFlow GPU

## Understanding the Code

### Key Functions

**Face Detection:**
```python
face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
```
- Returns list of face bounding boxes
- Works on grayscale images

**Preprocessing:**
```python
face = cv2.resize(face, (48, 48))           # Resize
face = face.astype('float32') / 255.0       # Normalize
face = np.expand_dims(face, axis=(0, -1))   # Reshape
```

**Prediction:**
```python
predictions = model.predict(face)           # Get probabilities
label = class_labels[np.argmax(predictions)] # Best emotion
confidence = np.max(predictions)            # Confidence score
```

## Emotion Classes Explained

| Emotion | Description | Facial Features |
|---------|-------------|----------------|
| **Angry** | Frustration, anger | Furrowed brows, tight jaw |
| **Happy** | Joy, contentment | Smile, raised cheeks |
| **Neutral** | No strong emotion | Relaxed face |
| **Sad** | Sadness, disappointment | Downturned mouth, drooping eyes |

## Future Enhancements

### Potential Improvements

- [ ] Add more emotion classes (Surprised, Fearful, Disgusted)
- [ ] Implement model retraining with custom dataset
- [ ] Add emotion history tracking over time
- [ ] Create emotion intensity meter
- [ ] Save screenshots of detected emotions
- [ ] Add audio feedback for detected emotions
- [ ] Implement deep learning-based face detection (MTCNN, RetinaFace)
- [ ] Export emotion statistics and analytics
- [ ] Multi-language support for UI
- [ ] Web application interface

### Model Improvements

- [ ] Train with larger datasets (AffectNet, RAF-DB)
- [ ] Experiment with modern architectures (ResNet, EfficientNet)
- [ ] Data augmentation for improved generalization
- [ ] Transfer learning from larger pre-trained models
- [ ] Ensemble methods for better accuracy

### Technical Enhancements

- [ ] GPU acceleration support
- [ ] Batch processing for multiple faces
- [ ] Video file input support
- [ ] Recording functionality
- [ ] RESTful API for integration
- [ ] Mobile application (TensorFlow Lite)

## Applications

This emotion recognition system can be applied in:

- **Human-Computer Interaction** - Adaptive interfaces based on user emotions
- **Mental Health** - Mood tracking and monitoring
- **Education** - Student engagement analysis in e-learning
- **Customer Service** - Real-time customer satisfaction assessment
- **Entertainment** - Emotion-responsive gaming and media
- **Accessibility** - Tools for individuals with communication difficulties
- **Market Research** - Product and advertisement testing
- **Security** - Behavioral analysis systems

## Dataset Information

The model is trained on facial expression datasets such as:

- **FER-2013**: 35,887 grayscale 48×48 images
- **CK+**: Extended Cohn-Kanade dataset
- **JAFFE**: Japanese Female Facial Expression database

**Note**: The specific dataset depends on how `expression_model.h5` was trained.

## Technical Details

### Model Input/Output

**Input Tensor:**
```python
Shape: (batch_size, 48, 48, 1)
Type: float32
Range: [0.0, 1.0]
```

**Output Tensor:**
```python
Shape: (batch_size, 4)
Type: float32
Range: [0.0, 1.0]  # Softmax probabilities
```

### Haar Cascade Detection

- Pre-trained cascade: `haarcascade_frontalface_default.xml`
- Works with grayscale images
- Fast but less accurate than modern deep learning detectors
- Good for real-time applications

## Contributing

Contributions are welcome! Areas for contribution:
- Model improvements
- Additional emotion classes
- Performance optimizations
- Documentation enhancements
- Bug fixes

## References

### Papers
- **CNN for Facial Expression Recognition**: Goodfellow et al. (2013)
- **FER-2013 Dataset**: Challenges in Representation Learning, ICML 2013

### Libraries
- **OpenCV**: https://opencv.org/
- **TensorFlow**: https://www.tensorflow.org/
- **Keras**: https://keras.io/

### Datasets
- **FER-2013**: https://www.kaggle.com/datasets/msambare/fer2013
- **CK+**: http://www.consortium.ri.cmu.edu/ckagree/

## License

This project is for educational and research purposes.

## Acknowledgments

- OpenCV community for computer vision tools
- TensorFlow/Keras team for deep learning framework
- Dataset creators and annotators
- Research community for facial expression recognition techniques

---

**Note**: This is an educational project demonstrating real-time emotion recognition using classical and deep learning approaches. For production use, consider more robust face detection methods and larger emotion classification models.

## Contact & Support

For questions or issues, please review the troubleshooting section or check that all dependencies are correctly installed.

---

**Last Updated**: March 2026
