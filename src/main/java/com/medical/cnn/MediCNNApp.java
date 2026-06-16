package com.medical.cnn;

import com.medical.cnn.gui.MainWindow;
import javafx.application.Application;
import javafx.scene.Scene;
import javafx.stage.Stage;

/**
 * Main application class for MediCNN - Revolutionary Medical Image Analysis System
 * 
 * @author AmirHosseinRasti
 */
public class MediCNNApp extends Application {
    
    private static final String APP_NAME = "MediCNN";
    private static final String APP_VERSION = "1.0.0";
    
    @Override
    public void start(Stage primaryStage) {
        try {
            // Create main window
            MainWindow mainWindow = new MainWindow();
            Scene scene = new Scene(mainWindow, 1400, 900);
            
            // Apply modern styling
            String cssPath = getClass().getResource("/css/modern-theme.css").toExternalForm();
            scene.getStylesheets().add(cssPath);
            
            // Configure stage
            primaryStage.setTitle(APP_NAME + " v" + APP_VERSION + " - Medical Image Analysis");
            primaryStage.setScene(scene);
            primaryStage.setMinWidth(1200);
            primaryStage.setMinHeight(700);
            primaryStage.show();
            
            System.out.println("MediCNN started successfully!");
            
        } catch (Exception e) {
            System.err.println("Error starting MediCNN: " + e.getMessage());
            e.printStackTrace();
        }
    }
    
    public static void main(String[] args) {
        launch(args);
    }
}
