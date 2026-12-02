"""Entry point. Swapping datasets = change two lines here."""

from dotenv import load_dotenv

from config import SERVER_PORT
from data.loader import load_and_train
from engine import ExplanationEngine
from ui import build_app

# --- Dataset selection (only place the dataset is named) ---
from datasets.california import load as dataset_loader
from profiles.housing import CALIFORNIA as PROFILE


def main():
    load_dotenv()

    print(f"Loading {PROFILE.name} and training model...")
    bundle = load_and_train(dataset_loader, PROFILE)

    print("Building explanation engine...")
    engine = ExplanationEngine(
        model=bundle["model"],
        background=bundle["background"],
        train_full=bundle["train_full"],
        profile=PROFILE,
    )

    print("Building UI...")
    app = build_app(engine, bundle["X_test"], bundle["y_test"], PROFILE)

    print(f"Launching on http://localhost:{SERVER_PORT}")
    app.launch(server_name="0.0.0.0", server_port=SERVER_PORT, share=False)


if __name__ == "__main__":
    main()