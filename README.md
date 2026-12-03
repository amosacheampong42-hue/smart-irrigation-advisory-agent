# Smart Irrigation Advisory Agent

This repository implements the complete Week 1–7 project.

## Components
- Week 1: NumPy farm representation, DIKW example, soil-water simulation and loop/vector timing.
- Week 2: PEAS specification and observe-think-act agent loop.
- Week 3: A* and uniform-cost search for field inspection routing.
- Week 4: Mamdani fuzzy controller with rainfall and moisture guardrails.
- Week 5: NumPy linear and logistic regression preprocessing and classification.
- Week 6: NumPy perceptron and backpropagation-trained MLP with gradient checking.
- Week 7: Integrated agent, fixed-seed train/test evaluation and baseline comparison.

## Demonstration
```bash
python main.py
```

## Browser dashboard
Start the browser dashboard from the project folder:

```bash
python web_app.py
```

Open `http://localhost:8000` on the computer running the app. To view it on a
phone, connect the phone to the same Wi-Fi, find the computer's IPv4 address
with `ipconfig`, and open `http://<computer-local-IP>:8000` on the phone.
If Windows Firewall prompts you, allow Python only on a trusted private
network. The dashboard displays the built-in sample simulation data; it does
not connect to real sensors or control irrigation equipment.

## Tests
```bash
python -m unittest discover -s tests -v
```

## Models and assumptions
The data and soil-water formulas are deliberately simplified educational simulations.
The project does not use real weather records or replace agronomic advice.
Rainfall efficiency is 80%, daily loss is `0.20 + 0.03 * max(temperature - 20, 0)`,
and irrigation is capped by a configurable 20 mm daily field allocation.

## Requirements
- Python 3
- VS Code
- Python extension for VS Code
- NumPy

## Setup
Open this folder in VS Code. Open Terminal > New Terminal and run:

```bash
python -m venv .venv
```

Activate the environment:

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

Windows Command Prompt:
```bat
.venv\Scripts\activate.bat
```

Install NumPy:
```bash
python -m pip install -r requirements.txt
```

## Run the Week 1 demonstration
```bash
python main.py
```

## Run the loop-versus-vector timing experiment
```bash
python -m src.timing_comparison
```

## Week 1 learning outcomes
- Represent farm measurements in a NumPy array.
- Explain the DIKW hierarchy using the irrigation domain.
- Perform numerical calculations with vectorised NumPy.
- Compare a Python loop with vectorised NumPy.
- Run a basic one-day soil-water simulation.

## Important modelling note
The rainfall efficiency and water-loss formula in this starter project are simplified assumptions for a classroom simulation. They are not validated irrigation recommendations for real farms. The assumptions must be documented and discussed in the final report.
