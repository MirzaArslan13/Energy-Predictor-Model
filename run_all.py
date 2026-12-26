import subprocess
import sys

api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", "8000"])
ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui/app.py"])
try:
    ui.wait()
except KeyboardInterrupt:
    pass
finally:
    api.terminate()
    ui.terminate()