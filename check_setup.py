"""Save your Gemini key and check that everything works.

    python check_setup.py

The key is saved in ~/forma-urbis-data, outside this project, so it can't be uploaded to GitHub by accident.
"""
from getpass import getpass

from rag import ANSWER_MODEL, EMBED_MODEL, KEY_FILE, Answer, Gemini, load_key

try:
    key = load_key()
    print("Found your saved Gemini key.")
except RuntimeError:
    key = getpass("Paste your Gemini key and press Return (it stays hidden as you paste): ").strip()

gemini = Gemini(key)
try:
    gemini.write("Set can_answer to true and answer with the word ready. used_passages is empty.", Answer)
    print(f"OK  answers     {ANSWER_MODEL}")
    gemini.embed(["test"])
    print(f"OK  embeddings  {EMBED_MODEL}")
except Exception as error:
    print(f"\nGemini said no: {str(error)[:300]}")
    if "API key" in str(error):
        print("\nThe key looks wrong. Copy it again from https://aistudio.google.com/apikey")
        if KEY_FILE.exists():
            print(f"Then delete {KEY_FILE} and run this again.")
    elif "not found" in str(error).lower() or "404" in str(error):
        names = [m.name.removeprefix("models/") for m in gemini.client.models.list()]
        print("\nThat model may have been retired. Models your key can use now:")
        print("  " + "\n  ".join(n for n in names if "flash" in n or "embedding" in n))
        print("Pick a flash-lite model from the list and start with: ANSWER_MODEL=its-name bash start.sh")
    raise SystemExit(1)

if not KEY_FILE.exists():
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(key)
    KEY_FILE.chmod(0o600)
    print(f"Key saved in {KEY_FILE}")
