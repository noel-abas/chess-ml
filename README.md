# Chess ML

### Personal Chess Performance Analytics

Discover potential mating vulnerabilities, understand gameplay patterns, and turn historical chess games into personalized learning opportunities.

**Author:** Noel Abastillas  
**Institution:** Rowan University  
**Course:** CS07455 — Machine Learning  
**Semester:** Fall 2026  
**Version:** 1.0

---

## Overview

Chess ML is a machine learning-powered chess analytics application designed to help players identify potential tactical vulnerabilities across their historical chess games.

Players can upload chess game archives in Portable Game Notation (PGN) format, select their username, and automatically analyze their gameplay using a previously trained logistic regression model.

The current implementation focuses on identifying moves associated with newly introduced opponent forced checkmate opportunities in two to five moves.

Rather than requiring players to manually review every move across hundreds of games, Chess ML provides a centralized platform for identifying potential mating vulnerabilities, reviewing critical positions, and understanding recurring gameplay patterns.


## Application Screenshots

### Performance Dashboard

![Performance Dashboard](docs/screenshots/overview.png)
![Performance Dashboard](docs/screenshots/overview2.png)

### Game Analysis

![Game Analysis](docs/screenshots/game_analysis.png)
![Game Analysis](docs/screenshots/game_analysis2.png)
![Game Analysis](docs/screenshots/game_analysis3.png)

### Critical Moments

![Critical Moments](docs/screenshots/critical_analysis.png)

### Player Insights

![Player Insights](docs/screenshots/player_insights.png)

### Model and Methodology

![Model and Methodology](docs/screenshots/model_methodology.png)


## Problem and Motivation

Chess players accumulate large collections of historical games through online chess platforms. Although traditional chess engines provide detailed individual game analysis, identifying recurring vulnerabilities across an entire game history can require significant time and effort.

A player may also introduce a forced mating opportunity that their opponent fails to recognize. Consequently, the player might continue playing without realizing that their position was potentially vulnerable.

Chess ML investigates how supervised machine learning can help identify these situations and make historical gameplay data more accessible and useful.

## Project Objectives

- Automate portions of the historical game review process.
- Identify potential mating vulnerabilities using supervised machine learning.
- Provide personalized gameplay statistics.
- Allow users to review individual positions and flagged moves.
- Explore the effectiveness of different training data sources.
- Establish a foundation for additional tactical prediction models.

## Application Features

### Overview Dashboard

Provides a summary of the player's analyzed games, total moves, mating risk alerts, alert rates, and gameplay patterns.

### Import Games

Supports uploading one or more PGN files, identifying players, selecting a username, filtering by playing color, and performing batch analysis.

### Game Library

Allows users to search, filter, sort, and browse analyzed games based on opponents, results, colors, and mating risk alerts.

### Game Analysis

Provides an interactive chessboard for replaying historical games.

Users can navigate between moves, jump directly to flagged positions, inspect extracted position characteristics, and visualize mating risk scores throughout a game.

### Critical Moments

Collects flagged positions across all analyzed games into a centralized review interface.

Users can filter positions based on piece type, opponent, playing color, game outcome, and risk score.

### Player Insights

Aggregates model predictions to identify alert patterns associated with:

- Chess piece types
- Approximate game phases
- Playing colors
- Game outcomes
- Historical time periods

### Model & Methodology

Documents the machine learning pipeline, training datasets, feature extraction, model optimization, experiments, evaluation metrics, learned coefficients, and application architecture.

## Installation

### Prerequisites

- Python 3
- Git
- pip

The project was developed and tested locally using Python 3.15 on macOS.

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/chess-ml.git
cd chess-ml
```

Replace `YOUR_USERNAME` with the repository owner's GitHub username.

### Create a Virtual Environment

macOS and Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Launch the Application

From the root project directory:

```bash
python -m streamlit run website/app.py
```

Streamlit will open the application in a web browser.

The default local address is:

```text
http://localhost:8501
```

The repository includes the previously trained model, allowing users to perform predictions without retraining it.

Stockfish is not required for the application's normal inference workflow.

## How to Use Chess ML

1. Export your historical chess games in PGN format.
2. Launch the Chess ML application.
3. Navigate to Import Games.
4. Upload one or more PGN files.
5. Select Load Games.
6. Select the player whose moves you would like to analyze.
7. Select White, Black, or Both colors.
8. Select Analyze Games.
9. Explore the Overview dashboard.
10. Review individual games, critical moments, and player insights.

Analysis results are maintained within the current application session.

## Machine Learning Methodology

### Classification Objective

The model is designed to identify moves associated with newly introduced opponent forced mating opportunities in two to five moves, according to engine-generated training labels.

This is a binary classification problem.

| Label | Meaning |
|---|---|
| 0 | Target mating event not detected within the labeling procedure |
| 1 | Newly introduced opponent forced mate in two to five moves detected |

A negative label does not necessarily prove that a position is safe. Engine-generated labels depend on the search budget and labeling criteria.

### Data Sources

Two primary sources were used during model development:

1. Historical chess games.
2. The Lichess chess puzzle database.

Historical games provide examples of ordinary gameplay, while mating puzzles provide additional examples of relatively rare tactical situations.

The Lichess puzzle database is available at:

https://database.lichess.org/#puzzles

The original compressed database and historical player archives are not included in this repository.

### Training Dataset

| Source | Positive Examples | Negative Examples | Total |
|---|---:|---:|---:|
| Historical games | 23 | 7,683 | 7,706 |
| Lichess puzzles | 837 | 1,581 | 2,418 |
| Combined | 860 | 9,264 | 10,124 |

Stratified reservoir sampling was used to select candidate mating puzzles across mate-in-two, mate-in-three, mate-in-four, and mate-in-five categories.

Stockfish was subsequently used to verify candidates and generate classification labels.

### Feature Extraction

The model uses 13 raw features extracted from chess positions before and after a move.

| Feature | Description |
|---|---|
| Move number | Current full move number |
| Piece type | Type of piece moved |
| Is capture | Whether the move captures a piece |
| Gives check | Whether the move gives check |
| King rank | King's rank relative to the player's side |
| King moved | Whether the player's king moved |
| Attacked king neighbors before | Adjacent king squares attacked before the move |
| Attacked king neighbors after | Adjacent king squares attacked after the move |
| Adjacent friendly pieces | Friendly pieces surrounding the king after the move |
| Adjacent empty squares | Empty squares surrounding the king after the move |
| Opponent checking replies | Number of legal opponent checking moves |
| Opponent capturing replies | Number of legal opponent capturing moves |
| Opponent legal replies | Total number of legal opponent moves |

The python-chess library is used to reconstruct chess positions and extract board geometry and legal move information.

### Data Preprocessing

Numerical features are standardized using statistics calculated from the training dataset.

Categorical piece types are represented using one-hot encoding.

The same preprocessing parameters are saved with the model and reused during inference.

### Logistic Regression

The supervised learning model was implemented using NumPy.

The implementation includes:

- Logistic regression
- Sigmoid activation
- Weighted binary cross-entropy
- Newton's method
- Gradient and Hessian calculations
- L2 regularization
- Class weighting
- Validation-based decision threshold selection

The selected combined model uses a regularization parameter of 0.0001 and a positive class weight configuration of 0.5.

The trained coefficients, feature categories, preprocessing parameters, and decision threshold are stored in:

```text
outputs/mate_model_combined.npz
```

### Training and Inference

Stockfish is used during dataset preparation and label generation.

During normal application inference, Chess ML does not perform Stockfish searches. Instead, the application reconstructs positions, extracts features, applies preprocessing, and evaluates the saved logistic regression model.

## Model Evaluation

### Training Data Comparison

| Training Source | Average Precision | Precision | Recall |
|---|---:|---:|---:|
| Historical games | 0.372 | 15.38% | 66.67% |
| Lichess puzzles | 0.018 | 3.23% | 11.11% |
| Combined | 0.385 | 13.04% | 66.67% |

The combined training dataset achieved the highest validation average precision.

Puzzle-only training performed poorly when evaluated on historical gameplay. Distribution shift between puzzle positions and ordinary chess positions is a possible explanation for this result.

The improvement from combining datasets is relatively small and requires additional independent evaluation.

### Combined Model Validation Results

| Metric | Result |
|---|---:|
| Validation examples | 954 |
| Positive validation examples | 9 |
| True positives | 6 |
| False positives | 40 |
| True negatives | 905 |
| False negatives | 3 |
| Precision | 13.04% |
| Recall | 66.67% |
| F1 score | 0.218 |
| Average precision | 0.385 |

These results were reported by the training script during validation.

A standalone inference check previously differed by one positive classification. A numerical threshold tolerance adjustment was introduced, but complete consistency verification remains outstanding.

These results should not be interpreted as independent test performance.

## Product Demonstration Results

A local demonstration was conducted using a collection of 200 historical chess games.

| Metric | Result |
|---|---:|
| Games analyzed | 200 |
| Player moves analyzed | 4,161 |
| Mating risk alerts | 263 |
| Games containing alerts | 66 |
| Overall alert rate | 6.32% |
| Batch analysis time | Approximately 1.11 seconds |

These results demonstrate the application's functionality and local inference performance.

The demonstration games are not an independent model evaluation dataset.

## System Architecture

The application separates the machine learning implementation from the website and data processing services.

```text
PGN Import
    |
Game Reconstruction
    |
Feature Extraction
    |
Data Preprocessing
    |
Trained Logistic Regression Model
    |
Risk Scores and Classification
    |
Player Statistics
    |
Interactive Website
```

## Repository Structure

```text
chess-ml/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
├── experiments/
│   └── cluster_chess.py
├── features/
│   ├── expand_mate_dataset.py
│   ├── extract_features.py
│   ├── extract_reply_features.py
│   └── mate_features.py
├── labels/
│   ├── extract_mate_puzzles.py
│   ├── generate_mate_dataset.py
│   ├── generate_puzzle_dataset.py
│   └── label_utils.py
├── models/
│   ├── predict_mate.py
│   ├── train_mate_baseline.py
│   ├── train_mate_comparison.py
│   └── train_mate_tuned.py
├── outputs/
│   └── mate_model_combined.npz
└── website/
    ├── app.py
    ├── components/
    ├── services/
    │   ├── game_analysis.py
    │   ├── pgn_import.py
    │   └── player_statistics.py
    └── views/
        ├── dashboard.py
        ├── import_games.py
        ├── game_library.py
        ├── game_review.py
        ├── critical_moments.py
        ├── player_insights.py
        └── model_details.py
```

Training and experimentation scripts are provided for reference. Reproducing training requires obtaining the relevant datasets, configuring Stockfish, and preparing the corresponding local data directories.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Core application development |
| NumPy | Logistic regression and numerical computation |
| python-chess | Chess position reconstruction and move processing |
| Stockfish | Training label generation |
| Pandas | Data manipulation and aggregation |
| Streamlit | Interactive website |
| Lichess Puzzle Database | Additional training examples |
| Git and GitHub | Version control and source distribution |

## Limitations

Chess ML is a machine learning-based review tool rather than a replacement for a traditional chess engine.

- Model alerts are not confirmed forced checkmates.
- Risk scores are not calibrated probabilities.
- Negative predictions do not guarantee that a move is safe.
- The validation dataset contains relatively few positive examples.
- The model's validation precision indicates a substantial number of false alerts.
- Independent final model evaluation remains necessary.
- Approximate game phases are determined by move number.
- Puzzle positions and ordinary gameplay have different data distributions.
- The application does not independently verify whether every live prediction satisfies the original label eligibility conditions.
- The current implementation focuses exclusively on mating risk prediction.

## Future Development

Potential extensions include:

- Improved king safety and tactical features.
- Additional historical training data.
- Independent model evaluation.
- Alternative supervised learning algorithms.
- Offensive mating opportunity prediction.
- Missed fork detection.
- Missed pin detection.
- Missed skewer detection.
- Tactical defensive opportunity prediction.
- Personalized chess practice exercises.
- Alternative move analysis.
- Integration with online chess platforms.
- Persistent player profiles and analysis history.

## Academic Context

This project was developed as a final project for CS07455 Machine Learning at Rowan University during the Fall 2026 semester.

The project applies supervised learning, data preprocessing, feature extraction, logistic regression, regularization, class weighting, and experimental model evaluation within a functional software application.

## Acknowledgments

- Rowan University
- Lichess and its open puzzle database
- Stockfish
- python-chess
- NumPy
- Streamlit

## Author

Noel Abastillas

Computer Science — Rowan University