# Setup commands

In the chosen folder,

Windows:
```
git clone https://github.com/MemoMumb/roadster-sim.git
cd roadster-sim

py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -c "import roadster; print(roadster.__file__)"
```

MacOS:

```
git clone https://github.com/MemoMumb/roadster-sim.git
cd roadster-sim

python3 -m venv .venv
./.venv/bin/python -m pip install -e .
./.venv/bin/python -c "import roadster; print(roadster.__file__)"
```