# MediCNN Usage Guide

Complete guide for using MediCNN - Revolutionary Medical Image Analysis System

## Table of Contents
1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [GUI Usage](#gui-usage)
4. [Java API Usage](#java-api-usage)
5. [Training Models](#training-models)
6. [Medical Models](#medical-models)
7. [Image Preprocessing](#image-preprocessing)
8. [Best Practices](#best-practices)

## Installation

### Requirements
- Java JDK 17 or higher
- Maven 3.8 or higher
- 8GB RAM minimum (16GB+ recommended for training)

### Build from Source
```bash
git clone https://github.com/AmirHosseinRasti/MediCNN.git
cd MediCNN
mvn clean install
```

### Run the Application
```bash
mvn javafx:run
```

Or run the JAR:
```bash
java -jar target/MediCNN-1.0.0.jar
```

## Quick Start

### Using the GUI
1. Launch MediCNN
2. Click "Load Medical Image" to select an image
3. Select a model from the dropdown (e.g., Chest X-ray Pneumonia Detector)
4. Click "Analyze Image" to get predictions
5. View results in the results panel

### Using the Java API
```java
import com.medical.cnn.core.CNN;
import com.medical.cnn.core.CNNBuilder;
import com.medical.cnn.models.MedicalModels;
import com.medical.cnn.optimizers.Adam;
import com.medical.cnn.losses.CategoricalCrossentropy;

// Create a medical model
CNN model = MedicalModels.createChestXRayModel();
model.compile(new Adam(0.0001), new CategoricalCrossentropy());

// Load and analyze an image
Tensor image = MedicalImageLoader.loadImageAsTensor("xray.jpg", 224, 224);
Tensor prediction = model.predict(image);
```

## GUI Usage

### Main Interface Components

**Image Viewer Panel**
- Displays loaded medical images
- Supports drag-and-drop
- Automatic resizing to fit display

**Control Panel**
- Model selector dropdown
- Load image button
- Analyze button
- Training mode button
- Results display area

**Status Bar**
- Shows current operation status
- Displays processing progress
- Version information

### Supported Image Formats
- JPEG (.jpg, .jpeg)
- PNG (.png)
- TIFF (.tif, .tiff)
- DICOM (.dcm) - with appropriate plugins

### Model Selection

Available pre-configured models:
- **Chest X-ray Pneumonia Detector**: Detects pneumonia from chest X-rays
- **Brain MRI Tumor Classifier**: Classifies brain tumors from MRI scans
- **Skin Cancer Detector**: Identifies skin cancer from dermatological images
- **Cell Counter**: Counts and classifies cells in microscopy images
- **Diabetic Retinopathy Screener**: Screens for diabetic retinopathy

## Java API Usage

### Creating Custom Models

```java
import com.medical.cnn.core.CNNBuilder;

// Create custom architecture
CNNBuilder builder = new CNNBuilder(224, 224, 3);

builder.addConv2D(32, 3, 1, "same")
       .addActivation("relu")
       .addBatchNormalization()
       .addMaxPooling2D(2)
       .addDropout(0.25)
       .addConv2D(64, 3, 1, "same")
       .addActivation("relu")
       .addBatchNormalization()
       .addMaxPooling2D(2)
       .addFlatten()
       .addDense(128)
       .addActivation("relu")
       .addDense(numClasses)
       .addActivation("softmax");

CNN model = builder.build();
```

### Loading Images

```java
import com.medical.cnn.image.MedicalImageLoader;

// Load single image
Tensor image = MedicalImageLoader.loadImageAsTensor("path/to/image.jpg", 224, 224);

// Load batch from directory
Tensor batch = MedicalImageLoader.loadBatchFromDirectory("path/to/images/", 224, 224);
```

### Image Preprocessing

```java
import com.medical.cnn.image.ImagePreprocessor;

ImagePreprocessor preprocessor = new ImagePreprocessor();

// Normalize
Tensor normalized = ImagePreprocessor.normalize(image);

// Standardize
Tensor standardized = ImagePreprocessor.standardize(image);

// Data augmentation
Tensor augmented = preprocessor.randomHorizontalFlip(image);
augmented = preprocessor.randomBrightness(augmented, 0.2);
augmented = preprocessor.randomContrast(augmented, 0.2);
```

### Making Predictions

```java
// Set model to inference mode
for (Layer layer : model.getLayers()) {
    layer.setTraining(false);
}

// Predict
Tensor prediction = model.predict(image);

// Get top class
int topClass = 0;
double maxProb = Double.NEGATIVE_INFINITY;
for (int i = 0; i < prediction.getShape()[1]; i++) {
    double prob = prediction.get(0, i);
    if (prob > maxProb) {
        maxProb = prob;
        topClass = i;
    }
}

System.out.println("Predicted class: " + topClass);
System.out.println("Confidence: " + (maxProb * 100) + "%");
```

## Training Models

### Preparing Dataset

Organize your dataset as follows:
```
dataset/
├── train/
│   ├── class1/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── class2/
│   └── ...
├── val/
│   ├── class1/
│   └── ...
└── test/
    ├── class1/
    └── ...
```

### Training Configuration

```java
import com.medical.cnn.optimizers.Adam;
import com.medical.cnn.losses.CategoricalCrossentropy;

// Create and compile model
CNN model = CNNBuilder.createMedicalArchitecture(numClasses);
model.compile(new Adam(0.001), new CategoricalCrossentropy());

// Load data
Tensor trainData = MedicalImageLoader.loadBatchFromDirectory("dataset/train/", 224, 224);
Tensor trainLabels = loadLabels("dataset/train/"); // Custom label loading
Tensor valData = MedicalImageLoader.loadBatchFromDirectory("dataset/val/", 224, 224);
Tensor valLabels = loadLabels("dataset/val/");

// Train
model.train(trainData, trainLabels, 50, 32, valData, valLabels);
```

### Training Tips

1. **Start with a small learning rate** (0.0001 to 0.001)
2. **Use data augmentation** to prevent overfitting
3. **Monitor validation loss** - if it increases, reduce learning rate
4. **Use batch normalization** for faster convergence
5. **Apply dropout** for regularization
6. **Save checkpoints** during training

## Medical Models

### Chest X-ray Pneumonia Detector

**Input**: 224x224 RGB images
**Classes**: Normal, Pneumonia
**Use Case**: Pneumonia screening from chest X-rays

```java
CNN model = MedicalModels.createChestXRayModel();
model.compile(new Adam(0.0001), new CategoricalCrossentropy());
```

### Brain MRI Tumor Classifier

**Input**: 256x256 RGB images
**Classes**: Glioma, Meningioma, Pituitary, No Tumor
**Use Case**: Brain tumor classification from MRI scans

```java
CNN model = MedicalModels.createBrainMRIModel();
model.compile(new Adam(0.0001), new CategoricalCrossentropy());
```

### Skin Cancer Detector

**Input**: 224x224 RGB images
**Classes**: Melanoma, BCC, SCC, Benign
**Use Case**: Skin cancer detection from dermatological images

```java
CNN model = MedicalModels.createSkinCancerModel();
model.compile(new Adam(0.0001), new CategoricalCrossentropy());
```

### Cell Counter

**Input**: 128x128 RGB images
**Classes**: Configurable (default: 10 cell types)
**Use Case**: Cell counting and classification in microscopy

```java
CNN model = MedicalModels.createCellCounterModel();
model.compile(new Adam(0.001), new CategoricalCrossentropy());
```

### Diabetic Retinopathy Screener

**Input**: 512x512 RGB images
**Classes**: No DR, Mild, Moderate, Severe, Proliferative DR
**Use Case**: Diabetic retinopathy screening from retinal images

```java
CNN model = MedicalModels.createRetinopathyModel();
model.compile(new Adam(0.0001), new CategoricalCrossentropy());
```

## Image Preprocessing

### Medical-Specific Preprocessing

**Windowing (for X-rays/CT scans)**
```java
Tensor windowed = ImagePreprocessor.applyWindowing(image, 40, 400);
```

**Histogram Equalization**
```java
Tensor equalized = ImagePreprocessor.histogramEqualization(image);
```

**Noise Reduction**
```java
Tensor denoised = preprocessor.addGaussianNoise(image, 0.01);
```

### Data Augmentation

```java
ImagePreprocessor preprocessor = new ImagePreprocessor();

// Random flips
Tensor flipped = preprocessor.randomHorizontalFlip(image);
flipped = preprocessor.randomVerticalFlip(flipped);

// Brightness/contrast
Tensor adjusted = preprocessor.randomBrightness(image, 0.2);
adjusted = preprocessor.randomContrast(adjusted, 0.2);

// Rotation
Tensor rotated = preprocessor.randomRotation(image, 15);
```

## Best Practices

### For Medical Image Analysis

1. **Data Quality**: Ensure high-quality, properly labeled medical images
2. **Patient Privacy**: Anonymize all patient data before processing
3. **Validation**: Always validate models on separate test sets
4. **Clinical Validation**: Work with medical professionals for validation
5. **Continuous Learning**: Update models with new data regularly

### For Model Training

1. **Start Simple**: Begin with smaller models and datasets
2. **Monitor Metrics**: Track both loss and accuracy
3. **Early Stopping**: Stop training when validation loss stops improving
4. **Learning Rate Scheduling**: Reduce learning rate as training progresses
5. **Ensemble Methods**: Combine multiple models for better performance

### For Deployment

1. **Model Compression**: Consider model size for deployment
2. **Inference Speed**: Optimize for real-time applications
3. **Error Handling**: Implement robust error handling
4. **Logging**: Log predictions for audit trails
5. **Security**: Secure model weights and patient data

## Troubleshooting

### Common Issues

**Out of Memory Error**
- Reduce batch size
- Use smaller image dimensions
- Increase JVM heap size: `-Xmx8g`

**Poor Model Performance**
- Increase training epochs
- Add more data augmentation
- Try different learning rates
- Use deeper architectures

**Slow Training**
- Reduce image size
- Use GPU acceleration (if available)
- Reduce batch size
- Use simpler architectures

**GUI Not Starting**
- Ensure JavaFX is properly installed
- Check Java version (requires JDK 17+)
- Verify Maven dependencies

## Support

- **Documentation**: See README.md and this guide
- **Examples**: Check the `examples` package
- **Issues**: Report bugs on GitHub
- **Discussions**: Join community discussions

## Disclaimer

MediCNN is a research tool and should not be used as a substitute for professional medical diagnosis. Always consult qualified healthcare professionals for medical decisions. The developers are not responsible for any medical decisions made based on this software.

---

**Built with ❤️ for advancing medical AI research**
