# Unit Converter App

A desktop app with several small converters in one window, built with Python and Tkinter. It needs no extra packages.

A one-minute demo video is on [my website](https://johnvdoan.com/demo3.html).

## Converters

| Converter | What it does |
| --- | --- |
| Body Mass Index | Calculates the BMI and its category from centimeters and kilograms, or from feet, inches and pounds |
| Currency | Converts between 15 currencies with fixed demo rates |
| Data Size | Converts bits, bytes and larger units: decimal (KB to YB, steps of 1,000) or binary (KiB to YiB, steps of 1,024) |
| Temperature | Converts between Celsius, Fahrenheit and Kelvin |
| Time | Converts milliseconds, seconds, minutes, hours, days and weeks |
| Weight | Converts milligrams, grams, kilograms, metric tons, ounces, pounds and stones |

## Run it

Run the command in this folder (on Windows, type `python` instead of `python3`):

```bash
python3 main.py
```

If Python reports that `tkinter` is missing, install it first. The installers from python.org already include it.

- **Homebrew:** `brew install python-tk@3.14` (use the number of your Python version)
- **Ubuntu and Debian:** `sudo apt-get install python3-tk`

## Currency rates

The rates are fixed numbers in `main.py`, not live rates, so use them only for a demonstration. They cover AUD, BRL, CAD, CHF, CNY, EUR, GBP, HKD, INR, JPY, KRW, MXN, SGD, USD and VND.

The lists offer all 170 currencies from `data/currency.csv`. For the other 155, the app answers that it has no demo rate. To find a currency faster, empty the field, type a part of the name or code, and then open the list.

## Files

- `main.py`: the window, the menu and the converter pages
- `currencies.py`: reads the currency list
- `data/currency.csv`: names and codes of the currencies
