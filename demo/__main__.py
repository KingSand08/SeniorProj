"""Run the ToneAI demo.

    python -m demo                     # mock model (default)
    python -m demo --port 8080
"""

import argparse
from .model import MockEmotionModel
from .application import run

parser = argparse.ArgumentParser(description="ToneAI emotion recognition demo")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()

print(f"Starting ToneAI demo at http://{args.host}:{args.port}")
run(model=MockEmotionModel(), host=args.host, port=args.port)
