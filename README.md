
# Smart Irrigation Advisory Agent

This repository implements the complete Week 1–7 Smart Irrigation Advisory Agent project using Python, NumPy, artificial intelligence, search algorithms, fuzzy logic, and machine learning.

## Project Components

- **Week 1:** NumPy farm representation, DIKW example, soil-water simulation, and loop/vector timing.
- **Week 2:** PEAS specification and observe-think-act agent loop.
- **Week 3:** A* and Uniform Cost Search for field inspection routing.
- **Week 4:** Mamdani fuzzy controller with rainfall and soil-moisture guardrails.
- **Week 5:** NumPy linear and logistic regression preprocessing and classification.
- **Week 6:** NumPy perceptron and backpropagation-trained MLP with gradient checking.
- **Week 7:** Integrated agent, fixed-seed train/test evaluation, and baseline comparison.

## Requirements

- Python 3
- VS Code (recommended)
- Python extension for VS Code
- NumPy

## Installation and Setup

Clone or download the repository and open the project folder in VS Code.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows Command Prompt:

```bat
.venv\Scripts\activate.bat
```

Or on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

## Running the Project

Run the main demonstration:

```bash
python main.py
```

Run the browser dashboard:

```bash
python web_app.py
```

Open the following address in your browser:

```text
http://localhost:8000
```

To access the dashboard from a phone on the same Wi-Fi network, find your computer's IPv4 address using `ipconfig` and open:

```text
http://<computer-local-IP>:8000
```

The dashboard displays built-in sample simulation data. It does not connect to real sensors or control irrigation equipment.

## Running the Tests

Run all project tests:

```bash
python -m unittest discover -s tests -v
```

## Week 1 Experiments

Run the loop-versus-vector timing experiment:

```bash
python -m src.timing_comparison
```

## Models and Assumptions

The farm data and soil-water formulas are simplified educational simulations.

The model uses the following assumptions:

- Rainfall efficiency: 80%.
- Daily water loss: `0.20 + 0.03 * max(temperature - 20, 0)`.
- Daily irrigation is capped by a configurable 20 mm field allocation.

These assumptions are for classroom simulation and are not validated irrigation recommendations for real farms. The system does not replace professional agronomic advice.

## Project Objective

The Smart Irrigation Advisory Agent demonstrates how artificial intelligence and machine learning techniques can support irrigation decisions through farm data representation, intelligent agents, search algorithms, fuzzy logic, regression, perceptrons, and neural networks.
