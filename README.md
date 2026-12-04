# Smart Irrigation Advisory Agent

An educational Python project that demonstrates how an irrigation advisory system can combine sample farm data, rule-based decisions, fuzzy control, grid search, and NumPy machine-learning models. It includes a terminal demonstration and a browser dashboard that can be opened on a desktop or a phone on the same local network.

> **Important:** This is a classroom simulation. Its sample values and recommendations are not measured farm data, validated agronomic advice, or instructions to operate real irrigation hardware.

## Contents

- [Project objectives](#project-objectives)
- [What is implemented](#what-is-implemented)
- [Project layout](#project-layout)
- [Requirements and installation](#requirements-and-installation)
- [Run the terminal demonstration](#run-the-terminal-demonstration)
- [Run the browser dashboard](#run-the-browser-dashboard)
- [Run the tests and experiment](#run-the-tests-and-experiment)
- [Simulation data, rules, and assumptions](#simulation-data-rules-and-assumptions)
- [Limitations and work still needed](#limitations-and-work-still-needed)
- [Team contributions and submission checklist](#team-contributions-and-submission-checklist)

## Project objectives

The project explores how an intelligent agent can use field readings to support irrigation decisions. It brings together the assignment's data representation, agent design, search, fuzzy logic, and machine-learning topics in a small reproducible Python system.

The agent receives soil-moisture, temperature, and rainfall readings; applies rules and fuzzy inference to produce an illustrative water recommendation; and limits recommendations to a configured water allocation. A separate grid-search demonstration plans a route around blocked cells.

## What is implemented

| Assignment topic | Project implementation |
|---|---|
| Data and DIKW | NumPy sample farm data and a DIKW interpretation in `src/data_representation.py`. |
| Vectorized simulation | One-day soil-moisture balance in `src/soil_simulator.py`; loop-versus-NumPy timing experiment in `src/timing_comparison.py`. |
| Agent design | PEAS description in `src/peas.py`; reading validation and perceive-decide-act rules in `src/intelligent_agent.py`. |
| Agent integration and guardrails | Fuzzy recommendations, rainfall/moisture restrictions, and water-allocation handling in `src/fuzzy_controller.py`, `src/agent_loop.py`, and `src/agent.py`. |
| Search | A* and uniform-cost search on a grid with blocked cells in `src/search.py`. |
| Learning models | NumPy linear regression and logistic regression in `src/regression.py`, a perceptron in `src/perceptron.py`, and a feed-forward neural network with backpropagation and a gradient check in `src/neural_network.py`. |
| Evaluation | Seeded synthetic classification data, a train/test split, and classification metrics in `src/evaluation.py`. `main.py` prints a fixed-seed model comparison. |
| Dashboard | `web_app.py` serves a browser dashboard and a sample-data JSON endpoint; `web/index.html` contains the dashboard interface. |

The models use NumPy implementations; this project does not use a deep-learning framework. The classification dataset is generated synthetically and is not sensor or crop-yield data.

## Project layout

```text
Smart_Irrigation_Agent_Week1/
├── main.py                   # Terminal demonstration of the integrated examples
├── web_app.py                # Local web server for the dashboard
├── requirements.txt          # Python package dependencies
├── data/
│   └── farm_data_description.txt
├── src/
│   ├── agent.py               # Integrated advisory agent
│   ├── agent_loop.py          # Water allocation guardrail
│   ├── data_representation.py # Sample readings and DIKW example
│   ├── evaluation.py          # Synthetic data, split, and metrics
│   ├── fuzzy_controller.py    # Mamdani fuzzy controller
│   ├── intelligent_agent.py   # Sensor-reading validation and rules
│   ├── neural_network.py      # NumPy MLP and gradient check
│   ├── peas.py                # PEAS description
│   ├── perceptron.py          # NumPy perceptron
│   ├── regression.py          # NumPy linear/logistic regression
│   ├── search.py              # A* and uniform-cost search
│   ├── soil_simulator.py      # One-day soil-water balance
│   └── timing_comparison.py   # Loop/vectorization experiment
├── tests/
│   ├── test_full_system.py
│   ├── test_system.py
│   └── test_web_app.py
└── web/
    └── index.html             # Dashboard page
```

## Requirements and installation

- Python 3 (the project has been run with Python 3.13).
- NumPy, installed from `requirements.txt`.
- A modern browser for the dashboard.

Open Command Prompt and change to the project folder. If you extracted the supplied ZIP into the default Desktop location, the project folder is nested one level inside the outer folder:

```bat
cd "C:\Users\RICH SKY\Desktop\Smart_Irrigation_Agent_Week1\Smart_Irrigation_Agent_Week1"
```

Create and activate a virtual environment, then install the dependency:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

If `python` is not recognized, install Python and enable the option to add Python to `PATH`, then open a new terminal. In VS Code, open the inner project folder (the one containing `main.py` and `requirements.txt`) and select the virtual environment as the Python interpreter.

## Run the terminal demonstration

From the project folder:

```bat
python main.py
```

The output includes the sample field readings, fuzzy-agent water recommendations, an A* route and expansion count, classification metrics for the perceptron/logistic-regression/neural-network models, and the MLP gradient-check error.

## Run the browser dashboard

Start the dashboard server from the project folder:

```bat
python web_app.py
```

Keep that terminal open while using the dashboard. On the same computer, open **http://localhost:8000** in a browser. To stop the server, focus its terminal and press **Ctrl+C**.

### Open the dashboard on a phone

1. Connect the phone and computer to the same Wi-Fi network. A guest Wi-Fi network or mobile-data connection may prevent access.
2. On the computer, run `ipconfig` in Command Prompt and find the **IPv4 Address** for the active Wi-Fi adapter (for example, `192.168.1.23`). Do not use the example address literally.
3. On the phone, type the address into the browser's **address bar**, replacing the example with the computer's actual address: `http://192.168.1.23:8000`.
4. If Windows Firewall prompts you, allow Python on **private networks**. Do not expose this development server to public networks.

The server binds to all network interfaces so a device on the local network can connect. It has no authentication and is intended only for trusted local networks. The dashboard reads built-in sample data; it does not connect to sensors, save live readings, or control a pump or valve.

If the page does not load, confirm the server is still running, that both devices are on the same network, that you used the computer's current IPv4 address, and that the URL begins with `http://` and ends with `:8000`.

## Run the tests and experiment

Run the test suite from the project folder:

```bat
python -m unittest discover -s tests -v
```

The tests cover agent decisions and input validation, fuzzy-control restrictions, the water-allocation limit, route finding, model behavior, dashboard sample data, and related functionality.

Run the loop-versus-vectorized NumPy timing experiment:

```bat
python -m src.timing_comparison
```

The timing result depends on the computer and current system load. The script uses a fixed random seed, checks that the two calculations agree, and reports measured times; do not treat any single speed result as universal.

## Simulation data, rules, and assumptions

`src/data_representation.py` contains five **illustrative** field readings. The columns are soil moisture (percent), temperature (degrees Celsius), and rainfall (millimetres). They are not observations from an actual farm.

The one-day soil-water simulator uses these simplified assumptions:

- Effective rainfall is `0.80 × rainfall`.
- Daily water loss is `0.20 + 0.03 × max(temperature − 20, 0)`.
- Irrigation is added directly to the moisture percentage, and the result is clipped to the range 0–100.

The integrated agent is initialized with a 20 mm water allocation for its sample run. The fuzzy controller also has explicit restrictions: rainfall of at least 5 mm delays irrigation, soil moisture of at least 60% suppresses irrigation, and recommendations are capped by the available allocation. These are demonstration thresholds, not crop-specific settings.

The learning examples generate 600 synthetic records by default with a fixed seed. The target label is defined by the simulation rule `moisture < 38% and rainfall < 5 mm`; temperature is included as an input feature but does not determine that generated label. The split and model initialization use fixed seeds for reproducibility. Metrics therefore describe performance on this synthetic task only, not performance on real farms.

## Limitations and work still needed

- No live weather feed, sensor connection, persistent data store, or irrigation hardware integration is implemented.
- The dashboard is a read-only view of built-in sample readings and a sample route. Its timestamp is generated when the page data is requested; it is not a sensor-update timestamp.
- The current code does not implement a dry-season/wet-season simulation comparing the integrated advisor against a fixed irrigation schedule. That assignment evaluation still needs to be added before claiming those results.
- No real weather or agricultural dataset is included. If one is added, document its source, license, preprocessing, and any limitations.
- Thresholds and soil-water equations are simplified teaching choices. Consult qualified agricultural expertise and validate locally before using any irrigation policy outside this demonstration.
- `requirements.txt` currently lists NumPy without a pinned version. For a reproducible submission, test and pin the dependency version used for the final run.

## Team contributions and submission checklist

Fill in the actual contributors; do not leave invented names or contribution claims in the submitted copy.

| Team member |index number| | Work completed | Evidence/files |
|---|---|---|----|
| `[Acheampong Amos]` |`[UGR0202310098]`| `[Lead Week 1: Data representation, DIKW hierarchy, NumPy implementation and soil-water simulation. Lead Week 2: PEAS specification and intelligent agent loop. Lead Week 3: Uniform Cost Search and A* route planning. Lead Week 4: Fuzzy logic controller, water allocation rules and preprocessing.]` | `[src/data_representation.py, src/soil_simulator.py, src/timing_comparison.py, src/peas.py, src/agent.py, src/agent_loop.py, src/search.py, src/fuzzy_controller.py]` |
| `[Saaweh Kieron]`| `[UGR0202310110] `| `[Lead Week 5: Linear/logistic regression and gradient descent. Lead Week 6: Perceptron implementation and classification evaluation. Lead Week 7: Multi-layer perceptron, backpropagation and gradient checking.]` | `[src/regression.py, src/perceptron.py, src/neural_network.py, src/evaluation.py`] |
| `[Both members]`|`[System integration, testing, debugging, performance evaluation, comparison with the fixed irrigation schedule, report writing, GitHub repository management and the final project demonstration]`|`[main.py, tests/test_full_system.py, tests/test_system.py, tests/test_web_app.py, web_app.py, README.md] `| 

Before submission, check the assignment brief for all deliverables. The code and this README document the current implementation; any separately required report, demonstration, individual contribution statements, or missing seasonal-baseline evaluation should be completed and verified by the team.
