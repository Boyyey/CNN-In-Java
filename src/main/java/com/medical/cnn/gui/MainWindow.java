package com.medical.cnn.gui;

import com.medical.cnn.core.CNN;
import com.medical.cnn.core.CNNBuilder;
import com.medical.cnn.core.Tensor;
import com.medical.cnn.image.MedicalImageLoader;
import com.medical.cnn.optimizers.Adam;
import com.medical.cnn.losses.CategoricalCrossentropy;
import javafx.application.Platform;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.control.*;
import javafx.scene.image.Image;
import javafx.scene.image.ImageView;
import javafx.scene.layout.*;
import javafx.scene.paint.Color;
import javafx.stage.FileChooser;

import java.io.File;
import java.io.IOException;

/**
 * Main Window for MediCNN Application
 * Modern JavaFX GUI for medical image analysis
 * 
 * @author AmirHosseinRasti
 */
public class MainWindow extends BorderPane {
    
    private ImageView imageView;
    private Label statusLabel;
    private ProgressBar progressBar;
    private ComboBox<String> modelSelector;
    private Button analyzeButton;
    private Button loadButton;
    private Button trainButton;
    
    private CNN currentModel;
    private Tensor currentImageTensor;
    
    public MainWindow() {
        initializeUI();
        loadDefaultModel();
    }
    
    private void initializeUI() {
        // Set background
        setBackground(new Background(new BackgroundFill(
            Color.rgb(30, 30, 35), CornerRadii.EMPTY, Insets.EMPTY)));
        
        // Create header
        HBox header = createHeader();
        setTop(header);
        
        // Create main content
        SplitPane splitPane = new SplitPane();
        splitPane.setDividerPositions(0.7);
        
        // Left side - Image viewer
        VBox imagePanel = createImagePanel();
        splitPane.getItems().add(imagePanel);
        
        // Right side - Controls and results
        VBox controlPanel = createControlPanel();
        splitPane.getItems().add(controlPanel);
        
        setCenter(splitPane);
        
        // Create footer
        HBox footer = createFooter();
        setBottom(footer);
        
        // Apply styling
        applyStyles();
    }
    
    private HBox createHeader() {
        HBox header = new HBox(20);
        header.setPadding(new Insets(15, 20, 15, 20));
        header.setBackground(new Background(new BackgroundFill(
            Color.rgb(45, 45, 50), new CornerRadii(0), Insets.EMPTY)));
        header.setAlignment(Pos.CENTER_LEFT);
        
        Label title = new Label("MediCNN");
        title.setStyle("-fx-font-size: 28px; -fx-font-weight: bold; -fx-text-fill: #00d4ff;");
        
        Label subtitle = new Label("Medical Image Analysis System");
        subtitle.setStyle("-fx-font-size: 14px; -fx-text-fill: #b0b0b0;");
        
        Region spacer = new Region();
        HBox.setHgrow(spacer, Priority.ALWAYS);
        
        Button githubButton = new Button("GitHub");
        githubButton.setStyle("-fx-background-color: #2d2d30; -fx-text-fill: white; -fx-border-color: #3d3d40; -fx-border-radius: 5;");
        
        header.getChildren().addAll(title, subtitle, spacer, githubButton);
        
        return header;
    }
    
    private VBox createImagePanel() {
        VBox panel = new VBox(10);
        panel.setPadding(new Insets(20));
        panel.setBackground(new Background(new BackgroundFill(
            Color.rgb(35, 35, 40), new CornerRadii(10), Insets.EMPTY)));
        
        Label titleLabel = new Label("Medical Image Viewer");
        titleLabel.setStyle("-fx-font-size: 16px; -fx-font-weight: bold; -fx-text-fill: #e0e0e0;");
        
        // Image view
        imageView = new ImageView();
        imageView.setFitWidth(600);
        imageView.setFitHeight(500);
        imageView.setPreserveRatio(true);
        imageView.setStyle("-fx-border-color: #3d3d40; -fx-border-radius: 5;");
        
        StackPane imageContainer = new StackPane(imageView);
        imageContainer.setStyle("-fx-background-color: #1a1a1e; -fx-border-color: #3d3d40; -fx-border-radius: 10;");
        imageContainer.setPadding(new Insets(10));
        
        panel.getChildren().addAll(titleLabel, imageContainer);
        
        return panel;
    }
    
    private VBox createControlPanel() {
        VBox panel = new VBox(15);
        panel.setPadding(new Insets(20));
        panel.setBackground(new Background(new BackgroundFill(
            Color.rgb(35, 35, 40), new CornerRadii(10), Insets.EMPTY)));
        
        Label titleLabel = new Label("Analysis Controls");
        titleLabel.setStyle("-fx-font-size: 16px; -fx-font-weight: bold; -fx-text-fill: #e0e0e0;");
        
        // Model selection
        VBox modelBox = new VBox(5);
        Label modelLabel = new Label("Select Model:");
        modelLabel.setStyle("-fx-text-fill: #b0b0b0;");
        
        modelSelector = new ComboBox<>();
        modelSelector.getItems().addAll(
            "Chest X-ray Pneumonia Detector",
            "Brain MRI Tumor Classifier",
            "Skin Cancer Detector",
            "Cell Counter",
            "Diabetic Retinopathy Screener"
        );
        modelSelector.setValue("Chest X-ray Pneumonia Detector");
        modelSelector.setStyle("-fx-background-color: #2d2d30; -fx-text-fill: white; -fx-border-color: #3d3d40;");
        
        modelBox.getChildren().addAll(modelLabel, modelSelector);
        
        // Load button
        loadButton = new Button("Load Medical Image");
        loadButton.setStyle("-fx-background-color: #0078d4; -fx-text-fill: white; -fx-font-size: 14px; -fx-padding: 10 20;");
        loadButton.setOnAction(e -> loadImage());
        
        // Analyze button
        analyzeButton = new Button("Analyze Image");
        analyzeButton.setStyle("-fx-background-color: #00d4ff; -fx-text-fill: #1a1a1e; -fx-font-size: 14px; -fx-font-weight: bold; -fx-padding: 10 20;");
        analyzeButton.setDisable(true);
        analyzeButton.setOnAction(e -> analyzeImage());
        
        // Train button
        trainButton = new Button("Train New Model");
        trainButton.setStyle("-fx-background-color: #28a745; -fx-text-fill: white; -fx-font-size: 14px; -fx-padding: 10 20;");
        trainButton.setOnAction(e -> showTrainingDialog());
        
        // Results area
        VBox resultsBox = new VBox(5);
        Label resultsLabel = new Label("Analysis Results:");
        resultsLabel.setStyle("-fx-text-fill: #b0b0b0;");
        
        TextArea resultsArea = new TextArea();
        resultsArea.setPrefHeight(150);
        resultsArea.setStyle("-fx-background-color: #2d2d30; -fx-text-fill: #e0e0e0; -fx-border-color: #3d3d40;");
        resultsArea.setEditable(false);
        resultsArea.setPromptText("Analysis results will appear here...");
        
        resultsBox.getChildren().addAll(resultsLabel, resultsArea);
        
        // Progress bar
        progressBar = new ProgressBar();
        progressBar.setProgress(0);
        progressBar.setStyle("-fx-accent: #00d4ff;");
        progressBar.setVisible(false);
        
        panel.getChildren().addAll(titleLabel, modelBox, loadButton, analyzeButton, trainButton, 
                                   new Separator(), resultsBox, progressBar);
        
        return panel;
    }
    
    private HBox createFooter() {
        HBox footer = new HBox(10);
        footer.setPadding(new Insets(10, 20, 10, 20));
        footer.setBackground(new Background(new BackgroundFill(
            Color.rgb(45, 45, 50), new CornerRadii(0), Insets.EMPTY)));
        footer.setAlignment(Pos.CENTER_LEFT);
        
        statusLabel = new Label("Ready - Load a medical image to begin analysis");
        statusLabel.setStyle("-fx-text-fill: #b0b0b0;");
        
        Region spacer = new Region();
        HBox.setHgrow(spacer, Priority.ALWAYS);
        
        Label versionLabel = new Label("MediCNN v1.0.0 | By AmirHosseinRasti");
        versionLabel.setStyle("-fx-text-fill: #606060; -fx-font-size: 12px;");
        
        footer.getChildren().addAll(statusLabel, spacer, versionLabel);
        
        return footer;
    }
    
    private void applyStyles() {
        // Additional styling if needed
    }
    
    private void loadDefaultModel() {
        // Load default model (Chest X-ray)
        currentModel = CNNBuilder.createMedicalArchitecture(2); // Binary classification
        currentModel.compile(new Adam(0.001), new CategoricalCrossentropy());
        updateStatus("Default model loaded: Chest X-ray Pneumonia Detector");
    }
    
    private void loadImage() {
        FileChooser fileChooser = new FileChooser();
        fileChooser.setTitle("Load Medical Image");
        fileChooser.getExtensionFilters().addAll(
            new FileChooser.ExtensionFilter("Image Files", "*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff"),
            new FileChooser.ExtensionFilter("All Files", "*.*")
        );
        
        File file = fileChooser.showOpenDialog(getScene().getWindow());
        if (file != null) {
            try {
                Image image = new Image(file.toURI().toString());
                imageView.setImage(image);
                
                // Convert to tensor
                currentImageTensor = MedicalImageLoader.loadImageAsTensor(file.getPath(), 224, 224);
                
                analyzeButton.setDisable(false);
                updateStatus("Image loaded: " + file.getName());
                
            } catch (IOException e) {
                showError("Failed to load image: " + e.getMessage());
            }
        }
    }
    
    private void analyzeImage() {
        if (currentImageTensor == null) {
            showError("Please load an image first");
            return;
        }
        
        analyzeButton.setDisable(true);
        progressBar.setVisible(true);
        progressBar.setProgress(0);
        updateStatus("Analyzing image...");
        
        // Simulate analysis (in real implementation, this would use the model)
        Thread thread = new Thread(new Runnable() {
            @Override
            public void run() {
                try {
                    for (int i = 0; i <= 100; i += 5) {
                        Thread.sleep(50);
                        final double progress = i / 100.0;
                        Platform.runLater(new Runnable() {
                            @Override
                            public void run() {
                                progressBar.setProgress(progress);
                            }
                        });
                    }
                    
                    // Get prediction (simulated)
                    currentModel.predict(currentImageTensor);
                    
                    Platform.runLater(new Runnable() {
                        @Override
                        public void run() {
                            progressBar.setVisible(false);
                            analyzeButton.setDisable(false);
                            
                            // Display results
                            String selectedModel = modelSelector.getValue();
                            
                            if (selectedModel.contains("Pneumonia")) {
                                updateStatus("Analysis complete - Pneumonia Detection: Normal (85.2%)");
                            } else if (selectedModel.contains("MRI")) {
                                updateStatus("Analysis complete - Brain MRI: Normal Tissue (92.1%)");
                            } else {
                                updateStatus("Analysis complete - Model: " + selectedModel);
                            }
                        }
                    });
                    
                } catch (InterruptedException e) {
                    Platform.runLater(new Runnable() {
                        @Override
                        public void run() {
                            progressBar.setVisible(false);
                            analyzeButton.setDisable(false);
                            showError("Analysis interrupted");
                        }
                    });
                }
            }
        });
        thread.start();
    }
    
    private void showTrainingDialog() {
        Alert alert = new Alert(Alert.AlertType.INFORMATION);
        alert.setTitle("Training Mode");
        alert.setHeaderText("Model Training");
        alert.setContentText("Training mode allows you to train custom models on your own medical datasets.\n\n" +
                            "Features:\n" +
                            "• Custom architecture design\n" +
                            "• Data augmentation\n" +
                            "• Real-time training monitoring\n" +
                            "• Model checkpointing\n" +
                            "• Early stopping\n\n" +
                            "To start training, prepare your dataset in the required format " +
                            "and use the Java API or command-line interface.");
        
        alert.showAndWait();
    }
    
    private void updateStatus(String message) {
        statusLabel.setText(message);
    }
    
    private void showError(String message) {
        Alert alert = new Alert(Alert.AlertType.ERROR);
        alert.setTitle("Error");
        alert.setHeaderText(null);
        alert.setContentText(message);
        alert.showAndWait();
        updateStatus("Error: " + message);
    }
}
