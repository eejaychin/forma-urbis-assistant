#!/bin/bash
# Set everything up the first time, then start the app:   bash start.sh
# Score the assistant:   bash start.sh search   |   bash start.sh answer both (or keyword, meaning, agent)   |   bash start.sh report
# Your key, the libraries and the downloaded documents go in ~/forma-urbis-data, never in this folder.
cd "$(dirname "$0")" || exit 1
export PYTHONDONTWRITEBYTECODE=1
LIBRARIES="$HOME/forma-urbis-data/python"

if [ ! -x "$LIBRARIES/bin/streamlit" ]; then
  for candidate in python3.13 python3.12 python3.11 python3.14 python3; do
    if "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then PYTHON="$candidate"; break; fi
  done
  if [ -z "$PYTHON" ]; then
    echo "This needs Python 3.11 or newer. Install it from https://www.python.org/downloads/, open a new Terminal window, and run this again."
    exit 1
  fi
  echo "First-time setup. This takes a few minutes..."
  mkdir -p "$HOME/forma-urbis-data"
  "$PYTHON" -m venv "$LIBRARIES" && "$LIBRARIES/bin/pip" install --quiet --disable-pip-version-check -r requirements.txt \
    || { echo "Setup didn't finish. Check your internet connection and run this again."; exit 1; }
fi

[ -f "$HOME/forma-urbis-data/gemini_key.txt" ] || "$LIBRARIES/bin/python" check_setup.py || exit 1
"$LIBRARIES/bin/python" get_documents.py || exit 1

if [ $# -gt 0 ]; then
  exec "$LIBRARIES/bin/python" evaluate.py "$@"
fi
echo "Starting the app. To stop it, press Control and C."
exec "$LIBRARIES/bin/streamlit" run app.py --browser.gatherUsageStats false --server.showEmailPrompt false
