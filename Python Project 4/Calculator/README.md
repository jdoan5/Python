# Calculator (Tkinter) — Simple + Scientific

Two desktop calculators built with **Python** and **Tkinter**:

- **Simple Calculator** — standard four operations + clear/backspace + keyboard support  
- **Scientific Calculator** — extended functions (trig/log/powers), constants, and an **Ans** key for the last result

No third‑party dependencies are required to run either app from source.

---

## Quick start

### 1) Verify Python + Tkinter

- **Windows / macOS:** Tkinter is typically included with the official Python installer.
- **Linux (Ubuntu/Debian):** you may need:

```bash
sudo apt-get install python3-tk
```

(Optional) quick GUI check:

```bash
python tk_test.py
```

---

### 2) Run the apps

> These filenames include spaces — wrap them in quotes.

**macOS / Linux**
```bash
python3 "Simple Calculator.py"
python3 "Scientific Calculator.py"
```

**Windows (PowerShell)**
```powershell
py "Simple Calculator.py"
py "Scientific Calculator.py"
```

---

## What’s included

### Simple Calculator
- Basic operations: `+`, `−`, `×`, `÷`, decimals (`.`)
- Utility keys: **C** (clear all), **CE** (clear entry), **⌫** (backspace)
- Keyboard support: `0–9 . + - * / ( )`, `x` for multiply, and Enter/Esc/Backspace
- Allow-listed evaluation: only digits, `.`, `+ - * / ( )` and spaces are ever calculated; other characters you type are ignored

### Scientific Calculator
A separate app that you use with its on-screen buttons:
- Scientific functions: sin/cos/tan and their inverses (in radians), ln, log₁₀, √, powers and factorial
- **x²** and **x³** go after a number; the other function keys, including **1/x** and **x!**, go before it and open a bracket that you close with **)**
- **+/−** adds or removes a minus sign at the front of the display
- **%** divides a single number by 100 (50 becomes 0.5); after a longer calculation it only adds `/100` to the end
- Constants **π** and **e**, **Rand** (random number from 0 to 1) and **Ans** (the last result)
- Utility keys: **C** (clear everything, including the last result), **CE** (clear the display), **⌫** (backspace)
- **=** evaluates the display with Python’s built-ins removed and a fixed table of math functions

---

## Files

- `Simple Calculator.py` — main Simple Calculator app  
- `Scientific Calculator.py` — main Scientific Calculator app  
- `tk_test.py` — optional Tkinter smoke test (opens a small window)  
- `README.md` — this file

> Tip: `venv/` (or `.venv/`) should usually be excluded from Git via `.gitignore`.

---

## Troubleshooting

### Tkinter import errors
- On Linux, install `python3-tk` (see steps above).
- On Windows/macOS, reinstall Python from python.org and ensure “tcl/tk” is included.

### macOS button colors
Some macOS themes may ignore Tk button background colors; text and layout remain consistent.

---

## Portfolio demo pages (optional)

If you’re viewing this project through your portfolio site, you can link to your demo pages:
- `demo1.html` — Simple Calculator walkthrough video
- `demo2.html` — Scientific Calculator walkthrough video
