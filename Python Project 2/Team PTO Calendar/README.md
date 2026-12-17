# Team PTO Calendar

A small Flask app for a team's paid time off (PTO). You enter a name, the first and the last day, and the type of leave. The page lists all entries in one table.

## Run it

Run the commands in this folder (on Windows, type `python` instead of `python3`):

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install flask
flask --app app run --port 5001
```

Then open http://127.0.0.1:5001.

The last step uses port 5001, because on a Mac, AirPlay may already use Flask's default port 5000.

## How it works

- `app.py` has one route, `/`. It shows the page, and when you press **Add PTO**, it stores the entry and loads the page again.
- `templates/index.html` is the page with the form and the table.

## Limits

This is a practice project:

- The entries are kept in memory, so they are gone when the app stops.
- There is no login, and you can't change or delete an entry.
- The app doesn't compare the two dates, so it accepts an end date before the start date.
