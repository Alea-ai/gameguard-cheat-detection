# GameGuard - Cheat Detection System 🎮

So basically I wanted to build something that detects cheaters in games using machine learning. The idea is simple — if a player has suspiciously perfect aim, insane reaction time, and never misses headshots, something's probably off. Instead of hardcoding rules, I let the ML model figure it out by itself.

This is a project I built to practice unsupervised learning and data visualization. It's not perfect but it works pretty well!

---

## What it does

- Looks at player stats (accuracy, reaction time, headshot rate, movement speed)
- Uses ML to find players that behave way differently from everyone else
- Shows everything in an interactive dashboard
- You can upload your own CSV data or just run it on the demo data

---

## Tech I used

- Python
- Streamlit (for the web app)
- scikit-learn (Isolation Forest + Local Outlier Factor)
- Plotly (for the charts)
- Pandas / NumPy

---

## How to run it

1. Clone the repo or download the files

2. Install the dependencies:
```bash
pip install -r requirements.txt
```

3. Run the app:
```bash
streamlit run cheat_detection.py
```

It should open automatically in your browser at localhost:8501

---

## How it works

Basically the model trains on all the player data and learns what "normal" looks like. Anyone whose stats are way outside the normal range gets flagged as suspicious.

I used two models:
- **Isolation Forest** — isolates outliers by randomly splitting the data. Anomalies are easier to isolate so they get separated faster
- **Local Outlier Factor** — compares each player to their neighbors. If someone is way denser/sparser than the people around them, they get flagged

You can even run both at the same time and compare results which is pretty cool

---

## CSV format (if you want to upload your own data)

Your file needs these columns:

| Column | What it is |
|---|---|
| accuracy | aim accuracy in % |
| reaction_time | how fast they react in ms |
| headshot_rate | % of headshots |
| movement_speed | average speed |

player_id column is optional

---

## What I'd improve next

- Test it on a real game dataset (using synthetic data for now)
- Add real-time player monitoring
- Maybe try a neural network approach

---

## Notes

This is a prototype built for learning purposes. The data is generated, not from a real game. But the ML logic is real and would work the same way on actual player data.

---

Made by Alea — CS student, 2nd year
