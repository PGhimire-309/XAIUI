"""Entry point — run this from the project root."""

from dotenv import load_dotenv

from data import load_and_train
from engine import ExplanationEngine
from ui import build_app
from config import SERVER_PORT


def main():
    load_dotenv()

    print("Loading data and training model...")
    bundle = load_and_train()

    print("Building explanation engine...")
    engine = ExplanationEngine(
        model=bundle["model"],
        background=bundle["background"],
        train_full=bundle["train_full"],
    )

    print("Building UI...")
    app = build_app(engine, bundle["X_test"], bundle["y_test"])

    print(f"Launching on http://localhost:{SERVER_PORT}")
    app.launch(server_name="0.0.0.0", server_port=SERVER_PORT, share=False)


if __name__ == "__main__":
    main()