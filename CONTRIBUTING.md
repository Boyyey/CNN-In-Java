# Contributing to MediCNN

Thank you for your interest in contributing to MediCNN! This document provides guidelines and information for contributors.

## How to Contribute

### Reporting Bugs

Before creating bug reports, please check the existing issues as you might find that the bug has already been reported. When creating a bug report, please include:

- **Title**: Clear and descriptive
- **Description**: Detailed explanation of the bug
- **Steps to Reproduce**: Clear steps to reproduce the bug
- **Expected Behavior**: What you expected to happen
- **Actual Behavior**: What actually happened
- **Environment**: 
  - OS version
  - Java version
  - MediCNN version
- **Screenshots**: If applicable, add screenshots to help explain the problem

### Suggesting Enhancements

Enhancement suggestions are welcome! Please include:

- **Title**: Clear and descriptive
- **Description**: Detailed description of the enhancement
- **Motivation**: Why this enhancement would be useful
- **Examples**: Examples of how the enhancement would be used

### Pull Requests

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Style

- Follow Java naming conventions
- Use meaningful variable and method names
- Add Javadoc comments for public methods
- Keep methods focused and concise
- Follow the existing code structure

### Testing

- Write unit tests for new functionality
- Ensure all tests pass before submitting
- Test on multiple platforms when possible

### Documentation

- Update README.md if you change user-facing functionality
- Add Javadoc comments for new public APIs
- Update this CONTRIBUTING.md if you add new contribution guidelines

## Development Setup

### Prerequisites

- Java JDK 17 or higher
- Maven 3.8 or higher
- Git

### Building the Project

```bash
git clone https://github.com/AmirHosseinRasti/MediCNN.git
cd MediCNN
mvn clean install
```

### Running the Application

```bash
mvn javafx:run
```

### Running Tests

```bash
mvn test
```

## Project Structure

```
MediCNN/
├── src/
│   ├── main/
│   │   ├── java/
│   │   │   └── com/medical/cnn/
│   │   │       ├── core/           # Core CNN architecture
│   │   │       ├── layers/         # Neural network layers
│   │   │       ├── optimizers/     # Optimization algorithms
│   │   │       ├── losses/         # Loss functions
│   │   │       ├── image/          # Image processing
│   │   │       ├── gui/            # JavaFX GUI
│   │   │       ├── models/         # Pre-configured models
│   │   │       └── examples/       # Usage examples
│   │   └── resources/
│   │       └── css/               # Stylesheets
│   └── test/
│       └── java/
├── pom.xml
├── README.md
├── LICENSE
└── CONTRIBUTING.md
```

## Areas for Contribution

We welcome contributions in the following areas:

- **Additional Medical Models**: New pre-configured models for other medical imaging tasks
- **Performance Optimization**: Improving the efficiency of CNN operations
- **GUI Improvements**: Enhancing the user interface and user experience
- **Documentation**: Improving documentation and adding tutorials
- **Testing**: Adding more comprehensive test coverage
- **Bug Fixes**: Fixing reported issues

## License

By contributing to MediCNN, you agree that your contributions will be licensed under the MIT License.

## Contact

For questions or discussions, please open an issue on GitHub.
