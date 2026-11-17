# Installing TrueCost

TrueCost is a local web app. Before an LLM agent run starts, it forecasts how many tokens the run will use and sets a
calibrated budget. During the run it updates the forecast after every model request. It runs on your computer and
opens in your browser at http://127.0.0.1:8766. Nothing is sent anywhere except to your own local Ollama.

## What you need

| | Needed for | Notes |
|---|---|---|
| **Python 3.9 to 3.13** | everything | Download from https://www.python.org/downloads/. On Windows, tick *Add python.exe to PATH*. |
| **Ollama** | live runs only | Download from https://ollama.com/download. **Replay** mode, forecasts and every dashboard work without it. |
| **qwen2.5-coder models** | live runs only | `ollama pull qwen2.5-coder:7b` (4.7 GB) and optionally `ollama pull qwen2.5-coder:14b` (9 GB, needs about 16 GB of RAM). |

About 1 GB of disk space is needed for TrueCost and its libraries, plus the models. The first install downloads the
Python libraries, so it needs internet access.

## Install and start

**Windows**
1. Unzip `TrueCost-0.1.0.zip`.
2. Double-click `install_windows.bat` and wait for "Installed".
3. Double-click `start_windows.bat`. Your browser opens TrueCost. Close the black window to stop it.

**macOS**
1. Unzip `TrueCost-0.1.0.zip`.
2. Double-click `start_mac.command`. It installs on the first run, then starts. If macOS says the file can't be
   opened, right-click it, choose *Open*, then *Open* again.
3. Or, in Terminal inside the folder: `./install.sh`, then `./start.sh`.

**Linux**
1. `unzip TrueCost-0.1.0.zip && cd TrueCost-0.1.0`
2. `./install.sh`, then `./start.sh`.

Advanced: the wheel installs anywhere with `pip install truecost-0.1.0-py3-none-any.whl` (Python 3.9-3.13), then
run `truecost`.

## Options

`truecost --help` (or `./start.sh --help`, `start_windows.bat --help`):

* `--port 8800` uses another port.
* `--ollama http://HOST:11434` uses Ollama on another machine.
* `--no-browser` doesn't open a browser tab.
* `--where` prints the data folder.

## Where your data lives

The first start copies the model files into a data folder:

* Windows: `%LOCALAPPDATA%\TrueCost\artifacts`
* macOS: `~/Library/Application Support/TrueCost/artifacts`
* Linux: `~/.local/share/truecost/artifacts`

Every run you make is saved there in `runs.sqlite`, **including the task text you type**. Keep that file private.
Reinstalling never overwrites the data folder. To start fresh, delete the folder; it is recreated on the next start.

## Try it

1. Pick a library task, choose **Replay**, and press send. This needs no Ollama, and it shows the forecast, the budget
   and the recorded run.
2. With Ollama running, choose **Live** and type your own task.

## Limits

Budgets are validated only for qwen2.5-coder 7B and 14B, the V1 controller and the eight campaign task families. The
app labels anything else as outside the validated scope. The code-test runner for coding tasks runs in a separate
Python process with a time limit, but it is **not** a sandbox and does not block network access. Only run tests you
trust.

## Uninstall

Delete the environment, then the data folder if you want your runs gone:

* Windows: `%LOCALAPPDATA%\TrueCost`
* macOS/Linux: `~/.truecost-venv`, plus the data folder above
